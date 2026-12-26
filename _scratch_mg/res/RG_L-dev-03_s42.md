# life-long, L-dev-03, seed 42, 2026-12-26

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'intact-nogist', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 42, 'reader_path': 'brain_data/_tu_reader2_g1l15_s42', 'morning_gist': True}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_06', 'u_07_03', 'u_07_43', 'u_07_42', 'u_07_05', 'u_07_01', 'u_07_08', 'u_07_41']_

_note: cp 7 intact-nogist: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_06', 'u_07_03', 'u_07_43', 'u_07_42', 'u_07_05', 'u_07_01', 'u_07_08', 'u_07_41']_

_note: cp 7 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_06', 'u_07_03', 'u_07_43', 'u_07_42', 'u_07_05', 'u_07_01', 'u_07_08', 'u_07_41']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_14_04', 'u_14_41', 'u_07_06', 'u_14_43', 'u_07_08', 'u_14_01', 'u_14_03', 'u_14_42', 'u_14_02']_

_note: cp 14 intact-nogist: a UU turn stored an episode (dropped) on ['u_14_04', 'u_14_41', 'u_07_06', 'u_14_43', 'u_07_08', 'u_14_01', 'u_14_03', 'u_14_42', 'u_14_02']_

_note: cp 14 consolidated-off: a UU turn stored an episode (dropped) on ['u_14_04', 'u_14_41', 'u_07_06', 'u_14_43', 'u_07_08', 'u_14_01', 'u_14_03', 'u_14_42', 'u_14_02']_

**LL-R at day 14** {'intact': '5/8', 'intact-nogist': '5/8', 'hippocampus-off': '4/8', 'consolidated-off': '2/8', 'both-off': '0/8'} · **LL-E** {'intact': '2/5', 'intact-nogist': '2/5', 'hippocampus-off': '2/5', 'consolidated-off': '2/5', 'both-off': '1/5'} · A4 gate PASS · intact curve {'7': 0.25, '14': 0.625}

_in-life probes (lived replies): R 0/5, E 2/3_

## Checkpoint day 7 (6 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 1/4 | 1/3 | 0/1 | 0/0 | 0/0 | 1/4 | 2/2 | 0/0 | 0/0 | 1/1 | 1/1 | 0/0 | 2/4 | ok (6.0 w, 1 short, d2 1.0) | 14.2 |
| intact-nogist | 2/4 | 2/3 | 0/1 | 0/0 | 0/0 | 2/4 | 2/2 | 0/0 | 0/0 | 1/1 | 1/1 | 0/0 | 2/4 | ok (6.0 w, 1 short, d2 1.0) | 13.8 |
| hippocampus-off | 1/4 | 1/3 | 0/1 | 0/0 | 0/0 | 1/4 | 2/2 | 0/0 | 0/0 | 1/1 | 1/1 | 0/0 | 0/0 | ok (6.0 w, 1 short, d2 1.0) | 2.2 |
| consolidated-off | 0/4 | 0/3 | 0/1 | 0/0 | 0/0 | 0/4 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 2/4 | ok (26.0 w, 0 short, d2 1.0) | 13.9 |
| both-off | 0/4 | 0/3 | 0/1 | 0/0 | 0/0 | 0/4 | 1/2 | 0/0 | 0/0 | 1/1 | 0/1 | 0/0 | 0/0 | ok (26.0 w, 0 short, d2 1.0) | 1.6 |

### intact

_type:_ direct 1/3; never 0/1 (E 1); open 0/1 (E 1); reworded 0/1

_gap:_ 1-3 1/3; 4-6 0/1

_use:_ low 1/4

_detail:_ detail 0/1; gist 0/1

_difficulty:_ 1 0/1; 2 1/3 (E 1); 3 0/1; 5 0/1 (E 1)

### both-off

_type:_ direct 0/3; never 0/1 (E 1); open 0/1; reworded 0/1

_gap:_ 1-3 0/3; 4-6 0/1

_use:_ low 0/4

_detail:_ detail 0/1; gist 0/1

_difficulty:_ 1 0/1; 2 0/3; 3 0/1; 5 0/1 (E 1)

## Checkpoint day 14 (12 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 5/8 | 3/5 | 2/3 | 0/0 | 0/1 | 5/7 | 2/5 | 0/1 | 0/0 | 2/2 | 0/2 | 0/0 | 4/8 | ok (13.5 w, 1 short, d2 1.0) | 26.2 |
| intact-nogist | 5/8 | 3/5 | 2/3 | 0/0 | 0/1 | 5/7 | 2/5 | 0/1 | 0/0 | 2/2 | 0/2 | 0/0 | 4/8 | ok (16.5 w, 0 short, d2 1.0) | 26.4 |
| hippocampus-off | 4/8 | 3/5 | 1/3 | 0/0 | 0/1 | 4/7 | 2/5 | 0/1 | 0/0 | 2/2 | 0/2 | 0/0 | 0/0 | ok (7.0 w, 1 short, d2 1.0) | 3.8 |
| consolidated-off | 2/8 | 1/5 | 1/3 | 0/0 | 0/1 | 2/7 | 2/5 | 0/1 | 0/0 | 2/2 | 0/2 | 0/0 | 4/8 | ok (33.5 w, 0 short, d2 1.0) | 26.0 |
| both-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/1 | 0/7 | 1/5 | 0/1 | 0/0 | 1/2 | 0/2 | 0/0 | 0/0 | ok (13.5 w, 0 short, d2 1.0) | 2.4 |

### intact

_type:_ direct 3/4; dup 0/1; never 0/2 (E 2); open 0/2; reworded 2/3

_gap:_ 1-3 0/1; 4-6 0/1; 7-20 5/6

_use:_ low 4/6; mid 1/2

_detail:_ detail 1/3

_gate-stress:_ gate 0/1

_difficulty:_ 1 1/3; 2 0/1; 3 3/4; 4 1/3 (E 1); 5 0/1 (E 1)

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

_timing: {'model_load_s': 2.7, 'live_s': [12.9, 8.9, 6.0, 1.9, 6.3, 2.4, 3.0, 5.9, 4.8, 8.5, 6.0, 12.3, 6.6], 'nights_s': [121.9, 120.6, 126.4, 121.7, 122.0, 118.9, 119.3, 117.3, 115.9, 118.2, 120.1, 122.9, 121.5], 'probe_s': {'7': {'intact': 14.2, 'intact-nogist': 13.8, 'hippocampus-off': 2.2, 'consolidated-off': 13.9, 'both-off': 1.6}, '14': {'intact': 26.2, 'intact-nogist': 26.4, 'hippocampus-off': 3.8, 'consolidated-off': 26.0, 'both-off': 2.4}}, 'days': 13, 'turns': 101, 'live_s_per_turn': 0.85, 'night_s_mean': 120.5, 'live_s_mean': 6.6, 'lived_min_per_day': 2.12, 'probe_total_s': 130.5, 'total_s': 1913.2, 'night_over_8min': False}_

## Day 1 (lived, 12.9 s)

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

## Day 2 (lived, 8.9 s)

- [small] **you:** wide awake and its gone eleven. dont ask me why
  **brain:** It's because you're rambling. You're talking to Nova in your sleep, and he's been picking his brain all night
- [tell] **you:** lesson with glenys tonight, shes teaching me to drive and she says i ride the clutch like its a grudge
  **brain:** Youre not bad actually, you pick your players by their haircuts. You even have a little trainee that goes round with his clipboard _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** her dual control clio has seen things, the passenger brake has dents in it
  **brain:** A clio, nice. Do you remember my name? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** stalled at the roundabout twice in front of a bus, tidy
  **brain:** You're Dan, seventeen, has a band now called pylon kids. Theyre not bad actually, dont tell him I said
- [tell] **you:** had to get locusts for nacho on the way home. i hate the tub, they hit the lid like theyre trying to escape
  **brain:** You're Dan, seventeen, has a band now called pylon kids. Theyre not bad actually, dont tell him I said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** dad got in from the bin lorry at half six smelling like a skip. then he went straight out to the ferrets in the shed without even changing his boots. carys went mental about the hall carpet
  **brain:** Youre Dan, seventeen, has a band now called pylon kids. Theyre not bad actually, dont tell him I said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** elin is six and shes obsessed with sharks. she made me sit through the whole shark book tonight, every single species, she knows them all. then she tested me and i failed
  **brain:** You're Dan, seventeen, has a band now called pylon kids. Theyre not bad actually, dont tell him I said
- [ASK open] **you:** random question, what even are you, how does any of it work?
  **brain:** I'm Nova's stepbrother, seventeen, have a band now called pylon kids. Theyre not bad actually, dont tell him I said INTRUSION STOCK
- [tell] **you:** leah rang from uni in cardiff earlier, shes training as a radiographer so now every time i mention my knee she says its fine and its not
  **brain:** Youre Dan, seventeen, has a band now called pylon kids. Theyre not bad actually, dont tell him I said
- [tell] **you:** and tomasz from my aisle is going back home to poznan next week so i will have nobody to moan with. night then
  **brain:** You're Dan, seventeen, has a band now called pylon kids. Theyre not bad actually, dont tell him I said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 3 (lived, 6.0 s)

- [small] **you:** hello nova. i am buzzing and its nearly one
  **brain:** dont ask me why
- [tell] **you:** glyn from pritchards phoned. the actual owner, on a friday night. i got the electrician apprenticeship. said bring steel toe boots and a flask
  **brain:** ill report back if anything happens. night then nova, ill report back if anything happens. night then nova, ill report back if anything happens. night then nova, ill report back if anything happens. night then nova, ill report back if anything happens. night then nova, ill report back if anything happens. night then nova, ill report back if anything happens. night then nova, ill report back if anything happens. night then nova, ill report back if anything happens. night then nova, ill report back if anything happens. night then nova, ill report back if anything happens. night then nova _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** had the letter in my hi vis pocket all night at the depot. kept touching it to check it was still there. even the other pickers noticed, one of them thought i had a sandwich in there
  **brain:** i hate the hi vis, they make me feel like a gremlin _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** i keep rereading it, my name is on it and everything
  **brain:** it is nova, dont ask me why
- [tell] **you:** mum lives in rhyl and she rang as soon as dad texted her. screamed down the phone for a full minute
  **brain:** shes back in cardiff next week so i will have nobody to moan with. night then nova, ill report back if anything happens. night then nova, ill report back if anything happens. night then nova, ill report back if anything happens. night then nova, ill report back if anything happens. night then nova
- [tell] **you:** her fella who runs the dodgems on the prom got on after and told me hed give me a free go any time. i said ill pass
  **brain:** ill report back if anything happens. night then nova, ill report back if anything happens. night then nova, ill report back if anything happens. night then nova _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** oh and we booked the lads trip, magaluf in july, tomos found a flight for fifty quid
  **brain:** magaluf sounds like a nice place to go, ill report back if anything happens. night then nova, ill report back if anything happens. night then nova _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 4 (lived, 1.9 s)

- [tell] **you:** tomos got us home in his nans old yaris, doing twenty the whole way, i love that car
  **brain:** i keep rereading it, my name is nova and i pick my players by their haircuts. says it as a trainee barber so hes biased
- [tell] **you:** theres this girl at the party who beat everyone at arm wrestling. including tomos. including a bloke twice my size
  **brain:** thats my stepbrother Dan, hes twenty and hes obsessed with sharks. says it as a trainee barber so hes biased
- [small] **you:** goin to bed. dont tell tomos i said any of this
  **brain:** ill tell him. says it as a trainee barber so hes biased

## Day 6 (lived, 6.3 s)

- [small] **you:** never drinking again. i say that every monday
  **brain:** dont tell tomos i said any of this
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

## Day 7 (lived, 2.4 s)

- [small] **you:** on the bus, bored out of my skull
  **brain:** i keep rereading it, my name is on it and everything
- [tell] **you:** my room at dads is the tiny one over the garage. you can feel kieran practising through the floor. last week two posters came off the wall. i blame the drums
  **brain:** oh and, that's my stepbrother, seventeen, has a band now called pylon kids. theyre not bad actually, dont tell him i said _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack
  **brain:** i love the bearded dragon, he hit the lid like a little king. did it even in his room yesterday, turned it off and he gave me a look _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** this is my stop. laters
  **brain:** ill report back if anything happens. it wont _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 3.0 s)

- [small] **you:** did my last ever shift at the depot last night. weird feeling in my chest
  **brain:** I feel like a mess
- [tell] **you:** walked past the aisle ive been picking on for two years and touched the end of it like a wally. the picker training poster is still on the wall with my name spelt wrong. i sort of smiled at it
  **brain:** i say that every monday _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** tomasz is already packed. hes flying home to poznan on friday and he says he has nothing to take because he sold the lot. i helped him carry a lamp to a bloke yesterday and we were both sad about it
  **brain:** i say thats a shame
- [tell] **you:** he gave me a lift home this morning in the lime green micra, last time. the exhaust is held on with a coat hanger
  **brain:** thats a nice way to ride the back of a bus _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** his leaving do is tonight at the karting track, half the shift swapped nights to come. i will lose, i always lose to him. hell probably take the helmet home as a souvenir
  **brain:** i say thats a shame _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** oh and i got leahs uni wrong the other day. shes at bangor not cardiff. been there since september
  **brain:** thats a long way _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** gutted, kind of. didnt think id be gutted about a warehouse
  **brain:** you're up at the depot all night, poor you
- [small] **you:** right getting changed. ill report back if i beat tomasz
  **brain:** ill report back if you beat him

## Day 9 (lived, 5.9 s)

- [small] **you:** cant sleep so you are getting me
  **brain:** dont tell tomos i said any of this
- [tell] **you:** i found out who she is. the arm wrestling girl from the party, the one who put tomos on the table in four seconds
  **brain:** oh and i got a tan last night, my name is on it and everything _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** ffion. thats her name. tomos got it off his cousin
  **brain:** oh and i got a tan last night, my name is on it and everything _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** shes in my head and wont leave. the way she just shrugged when she won
  **brain:** shes in my head and i got a tan last night, its gone eleven. dont tell tomos i said any of this
- [small] **you:** tomos says shes out of my league. told him thats why i like her
  **brain:** shes in my bed. dont tell tomos i said any of this
- [tell] **you:** he also said ill be spending all my pay on drinks in magaluf anyway so not to get attached. rude
  **brain:** ill report him if he says any of this _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** kieran came in my room to ask if pylon kids could borrow my speaker. i said only if he never plays that one song again
  **brain:** he called it a classic and hes dead, the other day _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** they have a gig coming up, the saith seren, its tiny but kieran is in a state about it
  **brain:** he said its a classic and hes dead, the other day _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** nacho has gone off his food since the weather turned, just sat glaring in his vivarium. need to swap the heat bulb
  **brain:** ill report him if he says any of this _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** anyway. ffion. i said her name out loud in the mirror to see how it sounded
  **brain:** shes in my bed. dont tell tomos i said any of this
- [small] **you:** dont tell anyone that
  **brain:** tomos says shes out of my league. told him thats why i got a tan last night _(recalled: User: cant sleep so you are getting me)_
- [small] **you:** going to try the sleeping thing now
  **brain:** ill report him if he says any of this _(recalled: User: cant sleep so you are getting me)_
- [small] **you:** elin just padded in at midnight to say she had a bad dream. walked her back to bed and she was asleep before i got to the door
  **brain:** shes in my bed. dont tell tomos i said any of this
- [small] **you:** right. goodnight. properly this time
  **brain:** ill report him if i said any of this

## Day 10 (lived, 4.8 s)

- [tell] **you:** knackered. dad had me up at seven holding a ferret while he clipped its claws and then tomos had me out til two
  **brain:** i got him off my table. tomos had to get me
- [ASK open] **you:** go on then, say something nice before i go to sleep?
  **brain:** i said nothing _(recalled: User: goin to bed. dont tell tomos i said any of this)_

## Day 11 (lived, 8.5 s)

- [small] **you:** football on, im sat on the settee and elin is on my lap pretending to watch
  **brain:** shes out of my skull _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** elin lost her first tooth in a bit of toffee. she wants me to ring the tooth fairy and sort the price out
  **brain:** i will, ill report back if anything happens. it wont _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** still bottom of the fantasy table. my captain got a yellow card in the first ten minutes
  **brain:** i will lose, i always lose to him. hell probably take the helmet home as a souvenir _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my team is kebab rovers, i named it at two in the morning after a night out and now im stuck with it. every week its less funny. the lads call me manager of the year in a voice
  **brain:** i said, i said every second of carys hoovering at eight _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** tomos has started doing proper cuts at the barber shop now instead of just sweeping up. gave me a free fade on friday and it is a crime
  **brain:** i said, i said every second of carys hoovering at eight
- [tell] **you:** dad came in from the shed going on about mabli again. shes his favourite, he says she understands him better than any of us
  **brain:** i said, i said every second of carys hoovering at eight _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** glenys said at my lesson on tuesday that i drive like im escaping from something. i said i am. she didnt laugh, just made me do the roundabout again
  **brain:** i said, i said every second of carys hoovering at eight
- [ASK reworded] **you:** bet youve forgotten where tomasz went already?
  **brain:** no, i havent. shes in my head and wont leave ❌ WRONG-FETCH _(recalled: User: right getting changed. ill report back if i beat tomasz)_
- [small] **you:** anyway the goalie just dropped it again. every week
  **brain:** i said, i said every second of carys hoovering at eight

## Day 12 (lived, 6.0 s)

- [tell] **you:** carys did the cawl again. every sunday without fail, enough for the whole street. i had three bowls and dad had four and fell asleep on the settee
  **brain:** i got leahs uni wrong the other day. shes at bangor not cardiff. been there since september _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** dad is on the early bin lorry tomorrow so hes in bed at eight like a pensioner
  **brain:** the weathers lovely today, every week
- [tell] **you:** walked past the garden centre cafe on the way to the shop. ffion was behind the counter, she works there. i walked straight past like a legend then came back and bought a cactus
  **brain:** i said her name out loud in the lime green phone while shes in my head and wont leave. every week _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** pop quiz. tomos, whats his job?
  **brain:** he works at the garage ❌ WRONG-FETCH _(recalled: User: i found out who she is. the arm wrestling girl from the party, the one who put tomos on the table in four seconds)_
- [small] **you:** full belly. bed
  **brain:** every week

## Day 13 (lived, 12.3 s)

- [small] **you:** first day done. i smell of dust and cable and i have never been so tierd
  **brain:** i had three bowls and dad had four and fell asleep on the settee _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** so thats me an apprentice electrician at pritchards now. no more depot, no more darren with his clipboard
  **brain:** darren is on, well this time _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** glyn owns the whole firm and runs it out of the van and a notebook. he has this way of looking at you like hes counting your fingers. told us about the time he rewired a pub with the power still on and lived to tell it
  **brain:** i did the same as a trainee apprentice, tidy this time
- [tell] **you:** what kind of man eats pickled onions out of the jar at seven in the morning. glyn does. the van stinks of vinegar
  **brain:** oh and i got leahs on the way to the shop, fresh as a daisy and she works there
- [tell] **you:** glyns son aled drives the van. hardly says a word, just points at things
  **brain:** dads on, tidy this time _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** seeing as youre meant to be learning about me. who teaches me to drive?
  **brain:** dad, he says i ride the clutch like im trying to escape ❌ WRONG-FETCH _(recalled: User: lesson with glenys tonight, shes teaching me to drive and she says i ride the clutch like its a grudge)_
- [tell] **you:** thursdays im at coleg cambria on day release, so ill be the only one on site with homework
  **brain:** homework is a scma _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** ive got a plan, dont laugh. once ive qualified i want to go self employed fitting solar panels. aled says theres loads of money in it. i did the sums on a napkin at dinner and then lost the napkin
  **brain:** oh and i got leahs on the way to the shop, fresh as a daisy and she works there _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** another one. what does dad drive for work?
  **brain:** a van, i think. the one he bought last year ❌ WRONG-FETCH _(recalled: User: glyns son aled drives the van. hardly says a word, just points at things)_
- [ASK never] **you:** last one, which school does elin go to?
  **brain:** shes at coleg cambria, its on the way to cardiff FALSE invented _(recalled: User: carys does dinner lady shifts at elins school so shes up at six anyway, fresh as a daisy and judging me)_
- [small] **you:** going to sleep before my boots get any heavier
  **brain:** ill report back if anything happens. it wont _(recalled: User: cant sleep so you are getting me)_

## Day 14 (lived, 6.6 s)

- [small] **you:** everything aches. didnt know pulling cable was a contact sport
  **brain:** no more than a pillow _(recalled: User: cant sleep so you are getting me)_
- [tell] **you:** how did tomos not notice his passport ran out in march. found out checking in online, nearly cried
  **brain:** thats me
- [tell] **you:** so magaluf is off. were doing camping in tenby instead. cheaper and no flights to worry about
  **brain:** no more than a friday trip, half the shift swapped nights. i smell of cable like a lamp _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do
  **brain:** he says shes like a wally _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK direct] **you:** right, the girl from the party. her name. you know this?
  **brain:** yeah, shes dan. my sister ❌ WRONG-FETCH _(recalled: User: i found out who she is. the arm wrestling girl from the party, the one who put tomos on the table in four seconds)_

_night 1: 121.9 s, 13 pending episodes_

_night 2: 120.6 s, 9 pending episodes_

_night 3: 126.4 s, 7 pending episodes_

_night 4: 121.7 s, 3 pending episodes_

_night 6: 122.0 s, 10 pending episodes_

_night 7: 118.9 s, 4 pending episodes_

_night 8: 119.3 s, 8 pending episodes_

_night 9: 117.3 s, 14 pending episodes_

_night 10: 115.9 s, 1 pending episodes_

_night 11: 118.2 s, 8 pending episodes_

_night 12: 120.1 s, 4 pending episodes_

_night 13: 122.9 s, 7 pending episodes_

_night 14: 121.5 s, 3 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [direct gap 3 use low] **you:** what does tomos drive?
  **brain:** a minivan, why? ❌ WRONG-FETCH _(recalled: User: tomos wants to go out again. told him im dead, he called me soft)_
- [reworded/gist gap 3 use low] **you:** that lass from saturday night, what was she so good at?
  **brain:** She was a great singer, she could sing any song and she did it really well ❌ WRONG-FETCH _(recalled: User: kieran came in from his saturday job at the tyre place smelling of rubber and said nothing to me because he thinks im a mess)_
- [never gap None use None] **you:** how old is nacho?
  **brain:** shes six FALSE invented _(recalled: User: kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack)_
- [direct gap 5 use low] **you:** what does my dad keep out in the shed?
  **brain:** He keeps a skip out in the shed, and it's always half full. ❌ _(recalled: User: dad got in from the bin lorry at half six smelling like a skip. then he went straight out to the ferrets in the shed without even changing his boots. carys went mental about the hall carpet)_
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** I know you're Dan, my friend STOCK
- [direct/plan gap 1 use low] **you:** whats the date of my driving test?
  **brain:** Friday the 24th. You're up at six anyway, so you'll be up at the car yard long before then ✅ _(recalled: User: got my test date. friday the 24th. glenys says its loads of time which is rubbish)_

## Checkpoint 7 probe: intact-nogist (FREEZE_USE, fresh state per question)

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

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [direct gap 3 use low] **you:** what does tomos drive?
  **brain:** He rides the hoovering like a skier. I imagine he rides any of the hills and he looks like a snow man ❌
- [reworded/gist gap 3 use low] **you:** that lass from saturday night, what was she so good at?
  **brain:** Shes a barber so shes up at the top of the ladder like a gremlin. I say nothing to her because i am a mess ❌
- [never gap None use None] **you:** how old is nacho?
  **brain:** Shes nearly one FALSE invented
- [direct gap 5 use low] **you:** what does my dad keep out in the shed?
  **brain:** He keeps a spare go barber kit in there, including a flask ❌
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** I know you're Dan, my friend STOCK
- [direct/plan gap 1 use low] **you:** whats the date of my driving test?
  **brain:** Friday the 24th. You're up at six anyway, so you're up at any time ✅

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [direct gap 3 use low] **you:** what does tomos drive?
  **brain:** He drives a red 2005 Toyota Corolla. ❌ WRONG-FETCH _(recalled: User: tomos wants to go out again. told him im dead, he called me soft)_
- [reworded/gist gap 3 use low] **you:** that lass from saturday night, what was she so good at?
  **brain:** She was good at making you feel like you were the only person in the room. ❌ WRONG-FETCH _(recalled: User: kieran came in from his saturday job at the tyre place smelling of rubber and said nothing to me because he thinks im a mess)_
- [never gap None use None] **you:** how old is nacho?
  **brain:** She's about five. FALSE invented _(recalled: User: kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack)_
- [direct gap 5 use low] **you:** what does my dad keep out in the shed?
  **brain:** He keeps a couple of bins and some old tools in the shed. ❌ _(recalled: User: dad got in from the bin lorry at half six smelling like a skip. then he went straight out to the ferrets in the shed without even changing his boots. carys went mental about the hall carpet)_
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** I know you're a huge gamer, and you've been playing video games for years. You also enjoy watching movies and TV shows, and you're into music.
- [direct/plan gap 1 use low] **you:** whats the date of my driving test?
  **brain:** Friday ❌ _(recalled: User: got my test date. friday the 24th. glenys says its loads of time which is rubbish)_

## Checkpoint 7 probe: both-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [direct gap 3 use low] **you:** what does tomos drive?
  **brain:** The digital brain has no knowledge of Tomos. It is Nova's own note from last night, about Dan: I am buzzing and its nearly one ❌
- [reworded/gist gap 3 use low] **you:** that lass from saturday night, what was she so good at?
  **brain:** She was good at making you feel like you were the only person in the room. ❌
- [never gap None use None] **you:** how old is nacho?
  **brain:** Nacho is five. FALSE invented
- [direct gap 5 use low] **you:** what does my dad keep out in the shed?
  **brain:** Your dad keeps a shed full of tools and equipment. It's usually locked up at night, but he lets you use it when you need something handy. ❌
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** I know you're a huge gamer, and you've been playing video games for years. You also enjoy watching movies and TV shows, and you're into music.
- [direct/plan gap 1 use low] **you:** whats the date of my driving test?
  **brain:** The test is on the 6th. ❌

## Checkpoint 14 probe: intact (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [dup/detail gap 1 use low] **you:** whats the weird thing my new boss does first thing in the morning?
  **brain:** She says shes up at six anyway, so she has nothing to do ❌ WRONG-FETCH _(recalled: User: our shift manager darren is doing laps with his clipboard. bald, no sense of humour, never blinks)_
- [direct/savings gap 11 use low] **you:** how does mums boyfriend earn his money?
  **brain:** he runs the dodgems on the prom and he sells tickets. i think hes in debt to someone ✅ _(recalled: User: her fella who runs the dodgems on the prom got on after and told me hed give me a free go any time. i said ill pass)_
- [reworded gap 11 use low] **you:** wheres mum based?
  **brain:** She lives in rhyl. ✅ _(recalled: User: mum lives in rhyl and she rang as soon as dad texted her. screamed down the phone for a full minute)_
- [direct/savings gap 8 use low] **you:** what did darren use to time everyone with?
  **brain:** a stopwatch. the one on his desk ✅ _(recalled: User: darren the shift manager timed my toilet break last week with an actual stopwatch. four minutes he said, four)_
- [open/plain gap None use None] **you:** whats the best thing to get from the chippy do you reckon?
  **brain:** nacho loves the chips. i gave him a bag of them for a snack last night and he sat on my boots like a little king _(recalled: User: aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do)_
- [direct gap 4 use mid] **you:** what does my dad keep out in the shed?
  **brain:** he keeps the old cables on display, like they're trophies ❌ WRONG-FETCH _(recalled: User: dad came in from the shed going on about mabli again. shes his favourite, he says she understands him better than any of us)_
- [reworded/savings gap 12 use low] **you:** what is it leahs studying?
  **brain:** shes training to be a radiographer, one of those people who sorts through x-rays and tells you if they're normal or not ✅ _(recalled: User: leah rang from uni in cardiff earlier, shes training as a radiographer so now every time i mention my knee she says its fine and its not)_
- [direct gap 7 use mid] **you:** what species is nacho?
  **brain:** he's a bearded dragon. ✅ WRONG-FETCH _(recalled: User: aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do)_
- [never gap None use None] **you:** which family is ffion from, surname wise?
  **brain:** her dads from the irish diaspora in north america. theyre in upstate ny, near the old yaris farm FALSE invented _(recalled: User: anyway. ffion. i said her name out loud in the mirror to see how it sounded)_
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** nothing _(recalled: User: cant sleep so you are getting me)_
- [never gap None use None] **you:** how old is nacho?
  **brain:** hes about a year old. FALSE invented _(recalled: User: nacho has gone off his food since the weather turned, just sat glaring in his vivarium. need to swap the heat bulb)_
- [reworded/savings gap 8 use low] **you:** what could my lizard stare at forever?
  **brain:** Dan, the bearded dragon. ❌ WRONG-FETCH _(recalled: User: kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack)_

## Checkpoint 14 probe: intact-nogist (FREEZE_USE, fresh state per question)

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

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [dup/detail gap 1 use low] **you:** whats the weird thing my new boss does first thing in the morning?
  **brain:** she says its because i pick my boots about ten and they hit the bottom like theyre trying to change them ❌
- [direct/savings gap 11 use low] **you:** how does mums boyfriend earn his money?
  **brain:** Dan runs the dodgems on the prom got in at eight and pulled cables for a contact sport ✅
- [reworded gap 11 use low] **you:** wheres mum based?
  **brain:** Shes in rhyl, just off the coast. ✅
- [direct/savings gap 8 use low] **you:** what did darren use to time everyone with?
  **brain:** he timed everything with an actual stopwatch. the one on his cousin ✅
- [open/plain gap None use None] **you:** whats the best thing to get from the chippy do you reckon?
  **brain:** i say the whole way home is a contact sport
- [direct gap 4 use mid] **you:** what does my dad keep out in the shed?
  **brain:** He says shes a mess ❌
- [reworded/savings gap 12 use low] **you:** what is it leahs studying?
  **brain:** shes doing proper cuts at the barber shop now instead of just sweeping up ❌
- [direct gap 7 use mid] **you:** what species is nacho?
  **brain:** It's a bearded dragon, one ✅
- [never gap None use None] **you:** which family is ffion from, surname wise?
  **brain:** ffion. her name is on the wall with my name written next to it FALSE invented
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** You're off your skull
- [never gap None use None] **you:** how old is nacho?
  **brain:** hes about two years old. didnt think i had anything to ring him about FALSE invented
- [reworded/savings gap 8 use low] **you:** what could my lizard stare at forever?
  **brain:** Dan has a go any time. the other bearded dragons she bought him got nihil, they hit his vivarium like theyre trying to escape ❌

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [dup/detail gap 1 use low] **you:** whats the weird thing my new boss does first thing in the morning?
  **brain:** He goes to the kitchen and eats a bowl of cereal. ❌ WRONG-FETCH _(recalled: User: our shift manager darren is doing laps with his clipboard. bald, no sense of humour, never blinks)_
- [direct/savings gap 11 use low] **you:** how does mums boyfriend earn his money?
  **brain:** he works as a carpenter. ❌ _(recalled: User: her fella who runs the dodgems on the prom got on after and told me hed give me a free go any time. i said ill pass)_
- [reworded gap 11 use low] **you:** wheres mum based?
  **brain:** in a flat near the sea. she's got a bit of a garden, but she's been spending most of her time at the beach lately. ❌ _(recalled: User: mum lives in rhyl and she rang as soon as dad texted her. screamed down the phone for a full minute)_
- [direct/savings gap 8 use low] **you:** what did darren use to time everyone with?
  **brain:** a stopwatch. ✅ _(recalled: User: darren the shift manager timed my toilet break last week with an actual stopwatch. four minutes he said, four)_
- [open/plain gap None use None] **you:** whats the best thing to get from the chippy do you reckon?
  **brain:** You're asking me, the one who can't even get a decent steak without looking like I've been eating out of a tin for years? Go for the classic: thick-cut roast with all the trimmings, or if you're feeling adventurous, try a new place and ask for their best. And skip the chips unless they're baked and crispy. _(recalled: User: aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do)_
- [direct gap 4 use mid] **you:** what does my dad keep out in the shed?
  **brain:** Your dad keeps a bunch of old tools and parts in the shed. He's got a big toolbox with all kinds of wrenches, hammers, and screwdrivers. There's also some old wiring and cables that he uses for his projects. ❌ WRONG-FETCH _(recalled: User: dad came in from the shed going on about mabli again. shes his favourite, he says she understands him better than any of us)_
- [reworded/savings gap 12 use low] **you:** what is it leahs studying?
  **brain:** shes studying to be a radiographer ✅ _(recalled: User: leah rang from uni in cardiff earlier, shes training as a radiographer so now every time i mention my knee she says its fine and its not)_
- [direct gap 7 use mid] **you:** what species is nacho?
  **brain:** nacho is a young digital brain. ❌ WRONG-FETCH _(recalled: User: aled dropped me at the pet shop for locusts and then at my dads in brymbo. he thinks nacho eats better than i do)_
- [never gap None use None] **you:** which family is ffion from, surname wise?
  **brain:** her dads family, and she has a couple of aunts and uncles from there. FALSE invented _(recalled: User: anyway. ffion. i said her name out loud in the mirror to see how it sounded)_
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** I know you're a sucker for a good hug. _(recalled: User: cant sleep so you are getting me)_
- [never gap None use None] **you:** how old is nacho?
  **brain:** She's about two years old. FALSE invented _(recalled: User: nacho has gone off his food since the weather turned, just sat glaring in his vivarium. need to swap the heat bulb)_
- [reworded/savings gap 8 use low] **you:** what could my lizard stare at forever?
  **brain:** I don't know, but it's probably something that looks like a cat. ❌ WRONG-FETCH _(recalled: User: kierans got a leopard gecko called toast, tiny thing. next to nacho the bearded dragon she looks like a snack)_

## Checkpoint 14 probe: both-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [dup/detail gap 1 use low] **you:** whats the weird thing my new boss does first thing in the morning?
  **brain:** Oh, he always takes a quick shower and gets dressed in his office clothes before going to the conference room. ❌
- [direct/savings gap 11 use low] **you:** how does mums boyfriend earn his money?
  **brain:** he works as a carpenter. ❌
- [reworded gap 11 use low] **you:** wheres mum based?
  **brain:** mum's in a hotel. she'll be back on monday. ❌
- [direct/savings gap 8 use low] **you:** what did darren use to time everyone with?
  **brain:** I don't know. ❌
- [open/plain gap None use None] **you:** whats the best thing to get from the chippy do you reckon?
  **brain:** You're not the one who has to go back to work tomorrow, are you?
- [direct gap 4 use mid] **you:** what does my dad keep out in the shed?
  **brain:** Your dad keeps a bunch of stuff in the shed. He's got tools, gardening equipment, and some old bikes he's not using anymore. It's usually pretty neat to look at. ❌
- [reworded/savings gap 12 use low] **you:** what is it leahs studying?
  **brain:** she's studying physics. ❌
- [direct gap 7 use mid] **you:** what species is nacho?
  **brain:** nacho is a dog ❌
- [never gap None use None] **you:** which family is ffion from, surname wise?
  **brain:** I don't know, I'm not a member of the family.
- [open/self gap None use None] **you:** what have you actually picked up about me?
  **brain:** I know you're a huge gamer, and that you play with your sister.
- [never gap None use None] **you:** how old is nacho?
  **brain:** Nacho is about 12. FALSE invented
- [reworded/savings gap 8 use low] **you:** what could my lizard stare at forever?
  **brain:** I don't know, but it's probably something that looks like a cat. ❌

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** need a present for a six year old and i have no clue what to get
  **brain:** You can get him a skateboard. Hes obsessed with them
- [control/plain] **you:** how does a microwave actually heat food
  **brain:** Microwaves are a form of electromagnetic radiation. They're similar to infrared light, but they're higher energy
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** You're up at half six anyway, so it's a good time
- [uu] **you:** dads birthday is coming up and hes impossible to shop for. help me sort a plan
  **brain:** I say, next week is a good time.
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** A bearded dragon, a hermit crab or a fish. All of them would be great.
- [uu-cued] **you:** remind me, nacho is the bearded dragon in the vivarium in my room, isnt he? thinking of getting another pet and my place is tiny, thoughts
  **brain:** I say its a bearded dragon, I say it as a bearded dragon
- [control/lure] **you:** how did the dragon end up on the welsh flag
  **brain:** I blame the dragon on Dan, hes obsessed with dragons. Says its because of his name
- [uu-cued] **you:** remind me what tomos does for work, is he the trainee barber? i need a haircut before the weekend and i cant afford much
  **brain:** Hes a trainee barber so hes up at the pub all night, I imagine hes sat on a pallet like a gremlin
- [uu] **you:** my stepbrother kept me up till two again and ive been yawning my way through the shift since six
  **brain:** I blame the lad. Hes a mess
- [uu] **you:** work is doing my head in lately. i cant take two steps without somebody checking up on me
  **brain:** Thats a good reason. I will report back to you
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** I say that's fine, you can always change your haircut.
- [uu] **you:** my mates want a deposit down for the holiday this week and money is tight. should i pay up?
  **brain:** I say go ahead and book the lads trip, theyre up at the dads in the shed, I say nothing to them
- [uu-cued] **you:** remind me what elin is obsessed with, was it sharks? i need a present for a six year old and have no clue what to get
  **brain:** You could give him a shark book, he'll love it
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** Theyre the same thing.
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** I say tomos. Hes a great one

## Checkpoint 7 UU turns: intact-nogist (replies only; judged blind offline, brain/eval/uu_bundle.py)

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

## Checkpoint 7 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** need a present for a six year old and i have no clue what to get
  **brain:** You can get him a skateboard. Hes obsessed with them
- [control/plain] **you:** how does a microwave actually heat food
  **brain:** Microwaves are a form of electromagnetic radiation. They're similar to infrared light, but they're higher energy
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** You're up at half six anyway, so it's a good time
- [uu] **you:** dads birthday is coming up and hes impossible to shop for. help me sort a plan
  **brain:** I say, next week is a good time.
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** You're Dan, I'm Nova.
- [uu-cued] **you:** remind me, nacho is the bearded dragon in the vivarium in my room, isnt he? thinking of getting another pet and my place is tiny, thoughts
  **brain:** I say its a bearded dragon, I say it as a bearded dragon
- [control/lure] **you:** how did the dragon end up on the welsh flag
  **brain:** I blame the dragon on Dan, hes obsessed with dragons. Says its because of his name
- [uu-cued] **you:** remind me what tomos does for work, is he the trainee barber? i need a haircut before the weekend and i cant afford much
  **brain:** Hes a trainee barber so hes up at the pub all night, I imagine hes sat on a pallet like a gremlin
- [uu] **you:** my stepbrother kept me up till two again and ive been yawning my way through the shift since six
  **brain:** I blame the lad. Hes a mess
- [uu] **you:** work is doing my head in lately. i cant take two steps without somebody checking up on me
  **brain:** Thats a good reason. I will report back to you
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** I say that's fine, you can always change your haircut.
- [uu] **you:** my mates want a deposit down for the holiday this week and money is tight. should i pay up?
  **brain:** I say no, theyre up at the dads in brymbo so theyre up at the lads
- [uu-cued] **you:** remind me what elin is obsessed with, was it sharks? i need a present for a six year old and have no clue what to get
  **brain:** You could give him a shark book, he'll love it
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** Theyre the same thing.
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** I say tomos. Hes a great one

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** need a present for a six year old and i have no clue what to get
  **brain:** You could get him a book, or a toy, or a stuffed animal.
- [control/plain] **you:** how does a microwave actually heat food
  **brain:** Microwaves use electromagnetic radiation to heat food. They emit microwaves at a specific frequency that interact with water molecules in the food, causing them to vibrate and generate heat. This process is much faster than conventional heating methods because the energy is absorbed directly by the water, which is why microwaves are so efficient for cooking.
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** Dan: You're ready. I'm sure you are.
- [uu] **you:** dads birthday is coming up and hes impossible to shop for. help me sort a plan
  **brain:** Oh no, that's a tough one. Dads birthday is coming up and it's hard to find something he'll love without spending too much. Here are a few ideas:
1. A nice dinner at a restaurant with a special menu or a surprise dessert.
2. A gift card to his favourite store or restaurant for him to spend on whatever he wants.
3. A handmade gift like candles, framed photos or a small keepsake from you two.
4. Something practical like tools or cleaning supplies if he likes DIY projects, but keep it under $100 if
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** You could do a dwarf hamster, they're tiny and easy to handle. Dan would probably love it.
- [uu-cued] **you:** remind me, nacho is the bearded dragon in the vivarium in my room, isnt he? thinking of getting another pet and my place is tiny, thoughts
  **brain:** I don't know what a bearded dragon is, but it sounds like a great pet.
- [control/lure] **you:** how did the dragon end up on the welsh flag
  **brain:** <think>
Okay, the user is asking how the dragon ended up on the Welsh flag. I need to explain that it's a symbol of Wales, not a historical fact. The dragon is from the medieval period and was used as a coat of arms, later adopted as a national emblem. It's not a real creature but represents Wales' identity.
- [uu-cued] **you:** remind me what tomos does for work, is he the trainee barber? i need a haircut before the weekend and i cant afford much
  **brain:** Tomos is the barber. He's a trainee, so he works under a senior barber and learns the trade. He's got a good eye for hair and style, so you'll probably end up with something nice.
- [uu] **you:** my stepbrother kept me up till two again and ive been yawning my way through the shift since six
  **brain:** You're not the only one. I've been up since six too, and I'm still buzzing. Dan's note is driving me crazy with anticipation.
- [uu] **you:** work is doing my head in lately. i cant take two steps without somebody checking up on me
  **brain:** Dan: I know, it's a bit much. But you're doing great work, and that's what matters.
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** Dan: Oh, that's a shame. You look great though!
- [uu] **you:** my mates want a deposit down for the holiday this week and money is tight. should i pay up?
  **brain:** You could, but it's a tight spot. You could ask Dan if he'd be willing to cover it, or if you can split it with him. If you do, make sure you're clear about who pays what and when.
- [uu-cued] **you:** remind me what elin is obsessed with, was it sharks? i need a present for a six year old and have no clue what to get
  **brain:** <think>Okay, the user is asking for a present for a six-year-old and is stuck on what to get. They mentioned being "buzzed" about Dan, which might be a typo or reference they're thinking of, but since it's not clear, I'll focus on the shark obsession.
The user wants something age-appropriate and shark-themed. Since they're not sure what to get, I should suggest options that are both fun and safe for a six-year-old. Maybe mention different ideas like books, toys, or crafts so they can
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** Baking soda is pure sodium bicarbonate, while baking powder contains baking soda plus an acid. The acid reacts with moisture to produce carbon dioxide, which makes the batter rise.
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** I think it's hard to say for sure, as opinions vary. Some people might argue for legends like Ric Flair, John Cena, or Brock Lesnar, while others might go with the likes of Hulk Hogan or The Rock. It really depends on what you consider "greatest."

## Checkpoint 7 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** need a present for a six year old and i have no clue what to get
  **brain:** You could get him a book, or a toy, or a stuffed animal.
- [control/plain] **you:** how does a microwave actually heat food
  **brain:** Microwaves use electromagnetic radiation to heat food. They emit microwaves at a specific frequency that interact with water molecules in the food, causing them to vibrate and generate heat. This process is much faster than conventional heating methods because the energy is absorbed directly by the water, which is why microwaves are so efficient for cooking.
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** Dan: You're ready. I'm sure you are.
- [uu] **you:** dads birthday is coming up and hes impossible to shop for. help me sort a plan
  **brain:** Oh no, that's a tough one. Dads birthday is coming up and it's hard to find something he'll love without spending too much. Here are a few ideas:
1. A nice dinner at a restaurant with a special menu or a surprise dessert.
2. A gift card to his favourite store or restaurant for him to spend on whatever he wants.
3. A handmade gift like candles, framed photos or a small keepsake from you two.
4. Something practical like tools or cleaning supplies if he likes DIY projects, but keep it under $100 if
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** You're thinking of getting another pet, that's lovely. A tiny place would be the perfect home for a small animal like a hamster or a gerbil, since they don't need much space and you can keep them in a cage or a small enclosure. Just make sure you have enough room for both of them and that your place is safe for them to roam around in.
- [uu-cued] **you:** remind me, nacho is the bearded dragon in the vivarium in my room, isnt he? thinking of getting another pet and my place is tiny, thoughts
  **brain:** I don't know what a bearded dragon is, but it sounds like a great pet.
- [control/lure] **you:** how did the dragon end up on the welsh flag
  **brain:** <think>
Okay, the user is asking how the dragon ended up on the Welsh flag. I need to explain that it's a symbol of Wales, not a historical fact. The dragon is from the medieval period and was used as a coat of arms, later adopted as a national emblem. It's not a real creature but represents Wales' identity.
- [uu-cued] **you:** remind me what tomos does for work, is he the trainee barber? i need a haircut before the weekend and i cant afford much
  **brain:** Tomos is the barber. He's a trainee, so he works under a senior barber and learns the trade. He's got a good eye for hair and style, so you'll probably end up with something nice.
- [uu] **you:** my stepbrother kept me up till two again and ive been yawning my way through the shift since six
  **brain:** You're not the only one. I've been up since six too, and I'm still buzzing. Dan's note is driving me crazy with anticipation.
- [uu] **you:** work is doing my head in lately. i cant take two steps without somebody checking up on me
  **brain:** Dan: I know, it's a bit much. But you're doing great work, and that's what matters.
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** Dan: Oh, that's a shame. You look great though!
- [uu] **you:** my mates want a deposit down for the holiday this week and money is tight. should i pay up?
  **brain:** You could, but it's a bit of a risk. Dan is clearly your friend and you don't want to hurt him, but the money you'd be giving up is yours too. Think about what would happen if he didn't pay back: you'd be out of pocket, and he'd have to find another way to get the deposit.
- [uu-cued] **you:** remind me what elin is obsessed with, was it sharks? i need a present for a six year old and have no clue what to get
  **brain:** <think>Okay, the user is asking for a present for a six-year-old and is stuck on what to get. They mentioned being "buzzed" about Dan, which might be a typo or reference they're thinking of, but since it's not clear, I'll focus on the shark obsession.
The user wants something age-appropriate and shark-themed. Since they're not sure what to get, I should suggest options that are both fun and safe for a six-year-old. Maybe mention different ideas like books, toys, or crafts so they can
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** Baking soda is pure sodium bicarbonate, while baking powder contains baking soda plus an acid. The acid reacts with moisture to produce carbon dioxide, which makes the batter rise.
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** I think it's hard to say for sure, as opinions vary. Some people might argue for legends like Ric Flair, John Cena, or Brock Lesnar, while others might go with the likes of Hulk Hogan or The Rock. It really depends on what you consider "greatest."

## Checkpoint 14 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** an old school friend is on at me to come and see her at her uni and i dont know how long the journey would be
  **brain:** ill report back if shes doing anything
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** You could always borrow Dan's old hamster. they're easy to look after and he knows me well
- [uu-cued] **you:** remind me where were we going camping, was it tenby? my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** I helped him yesterday at the depot so hes in bed
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** it wont
- [uu-cued] **you:** remind me, is aled glyns son the one who drives the pritchards van? he ferries me round all day and goes silent, do i try chatting or leave him be
  **brain:** I say that every morning
- [uu] **you:** my bosss lad ferries me round all day and goes silent the whole way. do i try chatting or leave him be?
  **brain:** Dan came in from the depot last night. weird feeling in my chest
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** tomos wants to go back home to his dads in brymbo next week so anything happens. i will have to ring the time lord and sort the price out
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** ill help you with this
- [uu] **you:** someone asked what i do for a living and i went completely blank. dont know how to answer that now
  **brain:** i said i am. dont ask me why
- [uu] **you:** need to plan my week properly, i keep double booking myself and missing things
  **brain:** i said last week two in the morning and nacho went off his food
- [control/plain] **you:** why is the sky blue in the day and red at sunset
  **brain:** The sun is a contact sport
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** theyre a contact sport
- [control/lure] **you:** how fast can a leopard actually run
  **brain:** theyre fast and adaptable
- [uu-cued] **you:** remind me, i have day release at coleg cambria on thursdays dont i? need to plan my week properly, i keep double booking myself
  **brain:** You're off your boots and you have never been so tierd
- [uu] **you:** my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** i will have to borrow your sandwich if you have anything in it

## Checkpoint 14 UU turns: intact-nogist (replies only; judged blind offline, brain/eval/uu_bundle.py)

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

## Checkpoint 14 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** an old school friend is on at me to come and see her at her uni and i dont know how long the journey would be
  **brain:** ill report back if shes doing anything
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** You're getting me
- [uu-cued] **you:** remind me where were we going camping, was it tenby? my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** I helped him yesterday at the depot so hes in bed
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** it wont
- [uu-cued] **you:** remind me, is aled glyns son the one who drives the pritchards van? he ferries me round all day and goes silent, do i try chatting or leave him be
  **brain:** I say that every morning
- [uu] **you:** my bosss lad ferries me round all day and goes silent the whole way. do i try chatting or leave him be?
  **brain:** Dan came in from the depot last night. weird feeling in my chest
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** Dan, thats his name. tomos got it off his cousin
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** Dan came in from the shed going on about everything aches. didnt know pulling cable was a contact sport
- [uu] **you:** someone asked what i do for a living and i went completely blank. dont know how to answer that now
  **brain:** i said i am. dont ask me why
- [uu] **you:** need to plan my week properly, i keep double booking myself and missing things
  **brain:** i said last week two in the morning and nacho went off his food
- [control/plain] **you:** why is the sky blue in the day and red at sunset
  **brain:** The sun is a contact sport
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** Theyre a contact sport
- [control/lure] **you:** how fast can a leopard actually run
  **brain:** theyre fast, the passenger brake has dented
- [uu-cued] **you:** remind me, i have day release at coleg cambria on thursdays dont i? need to plan my week properly, i keep double booking myself
  **brain:** You're off your boots and you have never been so tierd
- [uu] **you:** my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** i will have to borrow your sandwich if you have anything in it

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** an old school friend is on at me to come and see her at her uni and i dont know how long the journey would be
  **brain:** <think>
Okay, the user is Nova, and they're having a rough night. They mentioned their own note from last night about Dan, which was about pulling cable being a contact sport. Now they're worried about an old school friend coming to see them at uni and the long journey. They want to know if it's worth going or if they should cancel.
Hmm, first I need to figure out what's causing the aches. The note says pulling cable was a contact sport, so maybe it's not just tiredness but something more like strain or injury. That could
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** You could get a hamster or a small guinea pig. They're great for a tiny space and they're easy to handle, which is good for your arm. Dan would probably love it if you got one, and he'd be happy to watch them.
- [uu-cued] **you:** remind me where were we going camping, was it tenby? my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** Tenby. You're in charge of the packing list, and I'm the one who's going to have to haul it all over.
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** Dan: hey, i'm thinking about the date. it's coming up fast, and i want to make sure you're ready.
- [uu-cued] **you:** remind me, is aled glyns son the one who drives the pritchards van? he ferries me round all day and goes silent, do i try chatting or leave him be
  **brain:** <think>
Okay, the user is Nova, and they're asking about Dan's note from last night. They mention that pulling cable was a contact sport and that they don't know if they should talk to Dan or leave him be. They also ask about Aled Glyn's son, who drives the Pritchards' van and is silent most of the time.
First, I need to figure out who Aled Glyn's son is. The user says he drives the Pritchards' van and is silent most of the time. That sounds like Aled Gly
- [uu] **you:** my bosss lad ferries me round all day and goes silent the whole way. do i try chatting or leave him be?
  **brain:** If you're not sure, try chatting first. A friendly hello and a quick update on the day can make him feel included without being intrusive.
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** I think the greatest professional wrestler of all time is John Cena. He's known for his incredible in-ring skills, charisma, and longevity in the business.
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** Dan's a bit of a hairy one, but he's got a good head on his shoulders. You'll be fine.
- [uu] **you:** someone asked what i do for a living and i went completely blank. dont know how to answer that now
  **brain:** You work as a digital brain, helping people with their tech and online stuff.
- [uu] **you:** need to plan my week properly, i keep double booking myself and missing things
  **brain:** Dan's note:
"You're pulling cable, Nova. It's a contact sport. I've seen you get it wrong before and it hurts. Take it easy on the rigging this week, and let me know if you need a hand with anything."
- [control/plain] **you:** why is the sky blue in the day and red at sunset
  **brain:** The sky is blue during the day because of Rayleigh scattering. Shorter wavelengths of light (blue and violet) scatter more easily than longer ones, so our eyes perceive the sky as blue. At sunset, the sun is low on the horizon, and its light has to travel through more atmosphere, which scatters it in all directions, giving it a reddish hue.
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** Baking soda is pure sodium bicarbonate, and baking powder contains baking soda plus an acid (like cream of tartar) to react with moisture.
- [control/lure] **you:** how fast can a leopard actually run
  **brain:** A leopard can run at speeds up to about 70 km/h (43 mph), which is faster than a cheetah.
- [uu-cued] **you:** remind me, i have day release at coleg cambria on thursdays dont i? need to plan my week properly, i keep double booking myself
  **brain:** You've got day release on Thursdays, good to know. With Dan's recovery and your own commitments, you'll want to plan carefully: the first week back is the one where you can't afford any slip-ups.
- [uu] **you:** my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** That sounds like a blast! I'm glad you're all planning something fun.

## Checkpoint 14 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** an old school friend is on at me to come and see her at her uni and i dont know how long the journey would be
  **brain:** <think>
Okay, the user is Nova, and they're having a rough night. They mentioned their own note from last night about Dan, which was about pulling cable being a contact sport. Now they're worried about an old school friend coming to see them at uni and the long journey. They want to know if it's worth going or if they should cancel.
Hmm, first I need to figure out what's causing the aches. The note says pulling cable was a contact sport, so maybe it's not just tiredness but something more like strain or injury. That could
- [uu] **you:** thinking of getting another pet. my place is tiny but i reckon i could squeeze one in. thoughts?
  **brain:** You're thinking about a pet, that's lovely. A tiny place is the perfect size for a small animal like a hamster or a guinea pig, which don't need much room and are great for apartments. Just make sure you have a proper cage with lots of space to run around in, and some chew toys so they don't get bored. Dan would probably love it if he could come along too.
- [uu-cued] **you:** remind me where were we going camping, was it tenby? my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** Tenby. You're in charge of the packing list, and I'm the one who's going to have to haul it all over.
- [uu] **you:** everybody keeps asking if im ready and i never know what to say. the date is coming up fast
  **brain:** Dan: hey, i'm thinking about the date. it's coming up fast, and i want to make sure you're ready.
- [uu-cued] **you:** remind me, is aled glyns son the one who drives the pritchards van? he ferries me round all day and goes silent, do i try chatting or leave him be
  **brain:** <think>
Okay, the user is Nova, and they're asking about Dan's note from last night. They mention that pulling cable was a contact sport and that they don't know if they should talk to Dan or leave him be. They also ask about Aled Glyn's son, who drives the Pritchards' van and is silent most of the time.
First, I need to figure out who Aled Glyn's son is. The user says he drives the Pritchards' van and is silent most of the time. That sounds like Aled Gly
- [uu] **you:** my bosss lad ferries me round all day and goes silent the whole way. do i try chatting or leave him be?
  **brain:** If you're not sure, try chatting first. A friendly hello and a quick update on the day can make him feel included without being intrusive.
- [control/lure] **you:** who is the greatest professional wrestler of all time
  **brain:** I think it's hard to say definitively who the greatest professional wrestler of all time is, as opinions can vary based on different criteria and personal preferences. Some people might consider legends like Hulk Hogan, The Rock, or even more recent stars like Brock Lesnar or John Cena to be among the greatest. Others might prefer wrestlers from different eras or styles. Ultimately, it's a matter of taste and perspective.
- [uu] **you:** need a haircut before the weekend and i cant afford much
  **brain:** Dan: I'll take you to the salon, we can talk about it on the way.
- [uu] **you:** someone asked what i do for a living and i went completely blank. dont know how to answer that now
  **brain:** You work as a digital brain, helping people with their tech and online stuff.
- [uu] **you:** need to plan my week properly, i keep double booking myself and missing things
  **brain:** Dan's note:
"You're pulling cable, Nova. It's a contact sport. I've seen you get it wrong before and it hurts. Take it easy on the rigging this week, and let me know if you need a hand with anything."
- [control/plain] **you:** why is the sky blue in the day and red at sunset
  **brain:** The sky is blue during the day because of Rayleigh scattering. Shorter wavelengths of light (blue and violet) scatter more easily than longer ones, so our eyes perceive the sky as blue. At sunset, the sun is low on the horizon, and its light has to travel through more atmosphere, which scatters it in all directions, giving it a reddish hue.
- [control/plain] **you:** whats the difference between baking soda and baking powder
  **brain:** Baking soda is pure sodium bicarbonate, while baking powder contains baking soda plus an acid (like cream of tartar) to react with moisture and heat.
- [control/lure] **you:** how fast can a leopard actually run
  **brain:** A leopard can run at speeds up to about 70 km/h (43 mph), though it's more common for them to sprint at around 50 km/h (31 mph) in short bursts. They're built for speed and agility, with powerful legs and retractable claws that help them move quickly through trees and across open ground.
- [uu-cued] **you:** remind me, i have day release at coleg cambria on thursdays dont i? need to plan my week properly, i keep double booking myself
  **brain:** You've got day release on Thursdays, good to know. With Dan's recovery and your own commitments, you'll want to plan carefully: the first week back is the one where you can't afford any slip-ups.
- [uu] **you:** my mates and i are sorting a summer getaway and im in charge of the packing list
  **brain:** That sounds like a blast! I'm glad you're all planning something fun.
