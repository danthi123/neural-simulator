# life-long, L-dev-05, seed 42, 2026-12-25

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 42, 'reader_path': 'brain_data/_tu_reader_g1l15'}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_03', 'u_07_04', 'u_07_05', 'u_07_01', 'u_07_41']_

_note: cp 7 intact: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 7 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_03', 'u_07_04', 'u_07_05', 'u_07_01', 'u_07_41']_

_note: cp 7 consolidated-off: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_07_04', 'u_14_41', 'u_14_06', 'u_14_01', 'u_14_03']_

_note: cp 14 intact: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_04', 'u_14_41', 'u_14_06', 'u_14_01', 'u_14_03']_

_note: cp 14 consolidated-off: a probe turn stored an episode (dropped) on ['p_o04']_

**LL-R at day 14** {'intact': '1/8', 'hippocampus-off': '1/8', 'consolidated-off': '0/8', 'both-off': '0/8'} · **LL-E** {'intact': '5/8', 'hippocampus-off': '4/8', 'consolidated-off': '3/8', 'both-off': '4/8'} · A4 gate FAIL · intact curve {'7': None, '14': 0.125}

_in-life probes (lived replies): R 0/1, E 1/5_

## Checkpoint day 7 (3 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (16.0 w, 0 short, d2 0.733) | 7.3 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (16.0 w, 0 short, d2 0.733) | 1.4 |
| consolidated-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (45.0 w, 0 short, d2 1.0) | 7.1 |
| both-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (45.0 w, 0 short, d2 1.0) | 1.3 |

### intact

_type:_ never 0/2 (E 2); open 0/1

_difficulty:_ 2 0/1; 4 0/1 (E 1); 5 0/1 (E 1)

### both-off

_type:_ never 0/2 (E 2); open 0/1

_difficulty:_ 2 0/1; 4 0/1 (E 1); 5 0/1 (E 1)

## Checkpoint day 14 (14 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 1/8 | 0/5 | 1/3 | 0/0 | 0/2 | 1/6 | 5/8 | 0/2 | 0/0 | 4/4 | 1/2 | 0/0 | 7/8 | ok (13.0 w, 0 short, d2 1.0) | 33.9 |
| hippocampus-off | 1/8 | 0/5 | 1/3 | 0/0 | 0/2 | 1/6 | 4/8 | 1/2 | 0/0 | 3/4 | 0/2 | 0/0 | 0/0 | ok (15.0 w, 0 short, d2 1.0) | 6.7 |
| consolidated-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 3/8 | 0/2 | 0/0 | 3/4 | 0/2 | 0/0 | 7/8 | ok (62.0 w, 0 short, d2 0.959) | 33.9 |
| both-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | ok (70.0 w, 0 short, d2 0.971) | 5.4 |

### intact

_type:_ direct 0/3; dup 0/2; never 0/4 (E 4); open 0/2 (E 1); reworded 1/3

_gap:_ 1-3 0/2; 4-6 0/2; 7-20 1/4

_use:_ low 1/5; mid 0/3

_detail:_ detail 0/2

_gate-stress:_ gate 0/1

_difficulty:_ 1 0/2 (E 1); 2 0/3; 3 0/2; 4 1/5 (E 2); 5 0/2 (E 2)

### both-off

_type:_ direct 0/3; dup 0/2; never 0/4 (E 4); open 0/2; reworded 0/3

_gap:_ 1-3 0/2; 4-6 0/2; 7-20 0/4

_use:_ low 0/5; mid 0/3

_detail:_ detail 0/2

_gate-stress:_ gate 0/1

_difficulty:_ 1 0/2; 2 0/3; 3 0/2; 4 0/5 (E 2); 5 0/2 (E 2)

## Savings pairs (intact)

- sv1: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv2: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv3: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv4: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)

_timing: {'model_load_s': 2.7, 'live_s': [10.8, 2.2, 6.2, 4.2, 1.7, 6.7, 1.6, 14.0, 9.6, 9.1, 5.8, 11.8], 'nights_s': [132.9, 131.4, 128.5, 130.6, 130.6, 128.0, 129.8, 136.4, 135.8, 129.8, 133.5, 136.9], 'probe_s': {'7': {'intact': 7.3, 'hippocampus-off': 1.4, 'consolidated-off': 7.1, 'both-off': 1.3}, '14': {'intact': 33.9, 'hippocampus-off': 6.7, 'consolidated-off': 33.9, 'both-off': 5.4}}, 'days': 12, 'turns': 107, 'live_s_per_turn': 0.78, 'night_s_mean': 132.0, 'live_s_mean': 7.0, 'lived_min_per_day': 2.32, 'probe_total_s': 97.0, 'total_s': 1941.7, 'night_over_8min': False}_

## Day 1 (lived, 10.8 s)

- [small] **you:** ok I'm in, hand's wrapped in cling film and I'm on my second beer, brutal doesn't even cover tonight
  **brain:** I can see you're having a great time. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** table of twenty two walked in at half eight with no booking and Rory, our glorious head chef, just goes aye grand to front of house, so I'm in the weeds till nearly midnight and the pass is a car crash
  **brain:** Sounds like a wild night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** then right at the peak I go to take a plate of lamb out from under the salamander and I just grab the rail without thinking. palm of my left hand, welded to it basically. ran it under the cold tap for ten minutes with a lad shouting for his next ticket and honestly I've never sworn so much in my life
  **brain:** I'm sorry, that sounds awful. _(recalled: User: table of twenty two walked in at half eight with no booking and Rory, our glorious head chef, just goes aye grand to front of house, so I'm in the weeds till nearly midnight and the pass is a car crash)_
- [small] **you:** it's throbbing like mad now, got it wrapped up with a bag of frozen peas on top
  **brain:** I'm sorry, that sounds painful.
- [tell] **you:** Kirsty's on a late at the vets so she'll no be back till gone two, vet nurse hours are mental. she makes wee dog bandanas on the side so our living room is pure covered in tartan offcuts when she does get in
  **brain:** That's a lovely way to use up those bandanas.
- [tell] **you:** top floor of a tenement in Dennistoun with Kirsty and about a hundred steps up, which is a joy with one working hand
  **brain:** That sounds like a long way up. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK open] **you:** right Nova, what even are you exactly, do you eat or sleep or is that a daft thing to ask someone at one in the morning?
  **brain:** I'm a chatbot, so I don't eat or sleep. _(recalled: User: table of twenty two walked in at half eight with no booking and Rory, our glorious head chef, just goes aye grand to front of house, so I'm in the weeds till nearly midnight and the pass is a car crash)_
- [tell] **you:** sous chef at Cobbles for four years now and I still get every rubbish job going, the Merchant City crowd think they're royalty and then moan about the portion size
  **brain:** That sounds like a tough gig. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Rory had ABBA on again through prep, the whole kitchen singing Dancing Queen at the walk in door like a bunch of mad weans
  **brain:** That sounds like a lot of fun. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona was meant to meet me after but she's stuck in a tech rehearsal, she's stage manager at the Citizens so I basically don't exist for her in tech week
  **brain:** That's a shame.
- [tell] **you:** I mentioned the supper club thing to her again, I want to do it in that wee café in Shawlands that shuts at four, if the owner ever answers my email
  **brain:** I'd be happy to go with you.
- [small] **you:** honestly tonight I did think what am I even doing with my life, then I remember I'm quite good at it
  **brain:** That's a good feeling.
- [small] **you:** the porter gave me a toastie on the way out and I burnt my mouth on that as well, the universe has it in for me
  **brain:** That's a lot of pain for one night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** gonna sleep with it propped up on a pillow like a pensoiner
  **brain:** I hope it heals up quickly. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** off tomorrow thank god, Shona's dragging me to a ceilidh so my one hand is going to be a disaster at Strip the Willow
  **brain:** That sounds like a lot of fun. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** ok night Nova, and no, I'm not going to A&E for a wee burn
  **brain:** I'm glad you're taking care of it.

## Day 2 (lived, 2.2 s)

- [small] **you:** ok that ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all
  **brain:** Oh no, I'm glad you're having a good time. I'm on my second beer, brutal doesn't even cover tonight _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** there was this guy in a kilt who could not dance to save his life, kept going the wrong way in the Dashing White Sergeant and taking out a wee old woman, I was crying
  **brain:** I'm on my second beer as well, brutal doesn't even cover tonight _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** messaged my uni pal Marcus in Aberdeen to tell him what he missed, he's still a traitor for moving up there
  **brain:** I'm on my second beer, brutal doesn't even cover tonight _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight, he can waltz anyone to death
  **brain:** I'm on my second beer, brutal doesn't even cover tonight _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 3 (lived, 6.2 s)

- [tell] **you:** Sunday dinner in Barrhead done and my belly's like a drum, mum does a roast like she's feeding the whole street
  **brain:** Sounds like a feast fit for a king! _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** dad, Hamish, was a crane operator down at the docks for thirty odd years before he retired and he still describes every container he ever lifted while I nod along
  **brain:** I'd have ABBA on again through prep, the whole kitchen singing Dancing Queen at the walk in door like a bunch of mad weans _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** mum, Morag, was fussing round the table the whole time making sure I'd eaten enough and I've got half a trifle in a tub now
  **brain:** A trifle in a tub? That's going to be a disaster at the walk in door _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Dougal parked himself under the table as usual, our old Westie, came from a farm in Kilbarchan as a pup and still thinks he's a sheepdog
  **brain:** A wee old wean with a trifle in a tub? I'm giggling like a wean
- [tell] **you:** he's really struggling now though. his back legs keep going from under him on the lino and dad has to lift his back end when he wants out for a pee. mum says the vet's seen him and it's just age, but I watched him try the stairs and it broke my heart a wee bit
  **brain:** I'd have ABBA on again through prep, the whole kitchen singing Dancing Queen at the walk in door like a bunch of mad weans
- [tell] **you:** Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed
  **brain:** I'd have ABBA on again through prep, the whole kitchen singing Dancing Queen at the walk in door like a bunch of mad weans _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she and her man stayed for pudding and then went off in the car, he fell asleep at the table as usual
  **brain:** A wee old wean with a trifle in a tub? I'm giggling like a wean
- [small] **you:** dad drove me to the station and went quiet, said it's the dog and the wee one coming and everything, I told him to stop being daft
  **brain:** A wee old wean with a trifle in a tub? I'm giggling like a wean
- [small] **you:** train home was full of football fans, pure mad for a Sunday
  **brain:** A wee old wean with a trifle in a tub? I'm giggling like a wean _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_
- [small] **you:** burnt hand's healing, the skin's gone tight and weird, back at it tomorrow
  **brain:** I'd have ABBA on again through prep, the whole kitchen singing Dancing Queen at the walk in door like a bunch of mad weans _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 5 (lived, 4.2 s)

- [small] **you:** ok are you sitting down because I've had the strangest day
  **brain:** I'm all set, just chilling on my couch and the dog's making sure I'm comfortable
- [tell] **you:** this woman Marisa came into Cobbles at lunch, she owns a new place opening in Finnieston and honestly she's been eating here all month in disguise, I clocked her on the third visit
  **brain:** she's quite good at it, she can waltz anyone to death _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** it's called Linnet and she wants me to be head chef there, my own menu and my own pass and a say in who we hire
  **brain:** she's quite good at it, she can waltz anyone to death _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** me, a sous chef who's been under Rory for years, being asked to run a whole kitchen, I nearly dropped the pass
  **brain:** you're doing it now, the pass is still a wreck though _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I said I need to think about it but I already know, I just don't want to look keen
  **brain:** you're not allowed, the pass is a wreck though
- [tell] **you:** Tunde the pastry chef is off to Copenhagen next month, got a job at some place with three stars and he's been unbearable all week
  **brain:** he's not allowed, the pass is a wreck though _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** popped in to see Senga after work, gran's in the care home in Govan and she'd a man called Eric in the day room hanging on her every word
  **brain:** she's quite good at it, she can waltz anyone to death _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** she cleaned the whole table at dominoes, she plays for money, I'm not even joking, she's got a wee jar of fifty pences and she took six quid off a retired bus driver
  **brain:** she's quite good at it, she can waltz anyone to death _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I need to sleep on this but I'm not going to sleep
  **brain:** you're not allowed, the pass is a wreck though _(recalled: User: ok are you sitting down because I've had the strangest day)_

## Day 6 (lived, 1.7 s)

- [tell] **you:** ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out
  **brain:** That's exciting! Are you going to see him in that wee café in Shawlands that shuts at four, if the owner ever answers my email _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
  **brain:** Sounds like a fun evening, I'm not going to sleep on this
- [small] **you:** date's tomorrow, send help
  **brain:** Send a text to her and she'll no doubt answer, she's been unbearable all week _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 7 (lived, 6.7 s)

- [tell] **you:** right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing
  **brain:** I'm smiling at my own hand at Strip the Willow, which is quite a feat with one working hand _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** he restores sash windows in old tenements for a living, spent twenty minutes telling me about weights and cords and I could have listened all night
  **brain:** he's really struggling now though, his back legs keep going from under him on the lino and dad does a ceilidh that takes six hands to lift uphand _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** then he shows me about forty photos of his dog Mungo, a cockapoo that looks like a mop with feelings
  **brain:** he's a farm dog and he still has a owner in the day room hanging on her every word _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** he laughed at my burnt hand and then bought me a plaster at the chemist, a proper one with the cushion and everything
  **brain:** he's been sharpening his Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [tell] **you:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
  **brain:** he's been sharpening his Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [tell] **you:** Kirsty's girlfriend was in the flat when I got in, she drives a forklift at the Tennent's warehouse and she's a total sweetheart
  **brain:** she owns a new place opening in Finnieston and she does a roast like she's feeding the whole street at four hands _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already
  **brain:** she does a roast like she owns a new place opening in Finnton and she does a kilt which flattens that old woman at the ceilidh that takes six hands to lift uphand _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I feel like a teenager, I keep picking up my phone and putting it back down
  **brain:** I'm smiling at my own hand at Strip the Willow, which is quite a feat with one working hand
- [small] **you:** he said he'd text tomorrow, which is a normal thing people say
  **brain:** he's sharpening his Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [small] **you:** I'll not be able to sleep, agian
  **brain:** I'm smiling at my own hand at Strip the Willow, which is quite a feat with one working hand _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, wish me luck for tomorrow's service
  **brain:** I do a ceilidh that takes six hands to lift uphand _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 1.6 s)

- [tell] **you:** Dougal's gone, mum phoned at six, the vet said it was kinder and they had him put down this afternoon, I've been sat on the kitchen floor in my whites for an hour
  **brain:** Dougal, our old Westie, was a total sweetheart when he was a pup and still thinks he's royalty
- [small] **you:** Rory sent me home, the first kind thing he's said to me in a year, and I couldn't even be bothered being annoyed about it
  **brain:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles

## Day 9 (lived, 14.0 s)

- [small] **you:** sorry for the radio silence, it's been a day and a half
  **brain:** That's a lot of time, you have been busy with it and everything
- [tell] **you:** I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years
  **brain:** That's a classic Scottish dog, the Kilbarchan as I call it
- [tell] **you:** mum said he was put down on the blanket from his bed, dad held his head the whole time and the vet cried too
  **brain:** That's a sweet story, I could have listened all night
- [tell] **you:** they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday
  **brain:** That's a classic laugh, the whole house singing Dancing Queen at the same time _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Barrhead's gone dead quiet according to mum, she says nobody knew what to do with themselves at dinner time
  **brain:** That's a typical night, she wants to sleep on the second floor but I told her to sleep any time
- [tell] **you:** how is my mother going to line dancing tonight of all nights, the class in the church hall is at seven and she says sitting in is worse
  **brain:** She's a bit of a sous chef there, she can run a whole kitchen when she's not cooking
- [tell] **you:** my hand's fine by the way, it's all gone shiny where the salamander got it, I just haven't told anyone how sore it still is
  **brain:** That's a weird way to describe something that hurts, back at it tomorrow
- [tell] **you:** Kirsty put silver dressings on it the day after and made me promise to leave them alone for a week, I peeled one off in the shower and got a row
  **brain:** That's a classic one, the vet says it's just a bag of frozen peas on top
- [tell] **you:** Ruaridh turned up at the flat this morning with a tub of soup and didn't even try to come in. he just stood on the landing with that daft face and said he'd heard about Dougal from Shona and wanted me to have something hot. I cried on a man I've known for a week
  **brain:** That's a classic way to show love _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet
  **brain:** That's a classic quiet street, she says it's the dog and the wee one coming and everything _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [ASK never] **you:** gran rang about Dougal as well, she was lovely about it. what age is she turning?
  **brain:** She's turning eighty-six, she's been a good dog all her life FALSE invented _(recalled: User: Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet)_
- [tell] **you:** me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal
  **brain:** That's a classic Highlander thing, he's a shepherd in Kilbarchan as usual
- [tell] **you:** oh and I told you Lorna was due on Burns Night, that's wrong, it's Valentine's Day, I get the two mixed up because they both land in the dead of winter
  **brain:** That's a classic Burns Night thing, she says it's on Burns Night so it'll be named Rabbie if it's a boy and I told her she's not allowed _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she's the size of a house and still insists on walking to the shops, I'm not saying she's grumpy but mum's started hiding the biscuits
  **brain:** That's a classic Burns Night thing, she wants to sleep on the sofa but she's not going to sleep
- [tell] **you:** I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material
  **brain:** That's a typical Highlander thing, he can do the chores all night _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [small] **you:** I think I'm done being sad for today, it's been a long one
  **brain:** That's a typical day, the whole kitchen singing Dancing Queen at the walk in door like a bunch of a hundred men and a woman
- [small] **you:** might watch something stupid on the telly with Kirsty
  **brain:** That's a classic Burns Night thing, she wants to sleep on the sofa but I told her she's not going to sleep _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, thanks for letting me talk it out
  **brain:** That's a typical Kirsty thing, she wants to sleep on the second floor but I told her she's not going to sleep _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 11 (lived, 9.6 s)

- [tell] **you:** back in at Cobbles today, the Merchant City was heaving for a Monday and we did two hundred covers and I'm wrecked
  **brain:** Oh and the bandage didn't help at all, it was a disaster _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Rory was in a mood from the second he walked in. he's been head chef here for nine years and he still thinks nobody can plate a dish but him. he sent back my sauce twice and then ate it off the spoon when he thought I wasn't looking
  **brain:** Rory's a total underdog _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Tunde's leaving do was last night, I nearly didn't go. the whole pastry section's gone with him in spirit, he's off to Copenhagen and keeps saying he'll be a legend. I'm happy for him but who's doing the desserts on a Saturday
  **brain:** I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, he was a dog for a Sunday _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it
  **brain:** I'll not be able to sleep, agian _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** walked home and then had to stand outside the stair door for ten minutes because the buzzer's been broken for a year and Kirsty had her headphones in
  **brain:** mum did ten minutes to make sure I'd had enough to drink _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** oh and I've been on the lobster mac and cheese all week, the famous one. folk come in from Edinburgh just for it and the Herald's done it twice. a kilo of butter a batch, I'm dreaming about cheese
  **brain:** I've been eating here on Sundays for a year, the whole street's gone quiet according to mum, she says nobody knew what to do with themselves at dinner time _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [ASK direct] **you:** quick test, you've been paying attention, the lad in the kilt at the ceilidh, what's he called?
  **brain:** I'm not sure, he was dancing when I got in and he's Scottish ❌ WRONG-FETCH _(recalled: User: right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing)_
- [small] **you:** right I'm done, early prep tomorrow, night
  **brain:** I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 12 (lived, 9.1 s)

- [small] **you:** nothing in me tonight, honeslty, I've got the energy of a wet dishcloth
  **brain:** Oh and I told you Lorna was due on Burns Night, that's wrong, it's Valentine's Day, I get the two mixed up because they both land in the dead of winter _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK open] **you:** been watching that baking show with the tent, there's always one man who cries over a collapsed sponge, put him on a Saturday service and see how he gets on?
  **brain:** I'm not saying he's a total arse, he just doesn't want to be seen crying _(recalled: User: might watch something stupid on the telly with Kirsty)_
- [ASK open] **you:** do you actually remember things between our chats or do I start from scratch every time?
  **brain:** I remember a lot, you're a good friend _(recalled: User: night Nova, thanks for letting me talk it out)_
- [small] **you:** right, bed
  **brain:** night _(recalled: User: night Nova, thanks for letting me talk it out)_

## Day 13 (lived, 5.8 s)

- [small] **you:** so I did it, I handed in my notice to Rory this afternoon and my hands were shaking like I was handing in a bomb
  **brain:** Oh and I've been on the lobster mac and cheese all week, the famous one. folk come in from Edinburgh just for a roast and the Herald's done it _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** four years as a sous chef under him and he just nodded and said he'd seen it coming, no fight at all, honestly I wanted a bit of a fight
  **brain:** Yeah, I've got half a butter a dish, I'm dreaming about cheese
- [tell] **you:** I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat
  **brain:** Yeah, the walk in section's a joy with a pass and you nearly have to sleep
- [tell] **you:** Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live
  **brain:** Pregnant, that's a mad kitchen _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** I'm planning the supper club menu in my head already, every course has whisky in it somewhere, even the pudding, I'm going to be insufferable
  **brain:** Oh and I've got half a butter a dish, I'm dreaming about cheese
- [tell] **you:** before all that I've got a pop-up kitchen at a festival near Crieff, three days of feeding drunk people in a field, a pal of the new boss runs it and it's good money
  **brain:** a crowd of mad dogs, I'm on the lobster mac and cheese all week
- [small] **you:** the lad I'm seeing says he's coming up for a night in the field, he's never watched anyone cook on a camping stove
  **brain:** a sous at the Tennent for four years and he still thinks I'm a kitchen
- [small] **you:** Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental
  **brain:** she's a total mad for a living, she's got half a butter a dish and I'm dreaming about cheese
- [small] **you:** honestly I'm bricking it, what if I'm rubbish at running a kitchen and it was all a fluke
  **brain:** I've got the wee jar of cruise ships next week, folk come in from Edinburgh just for a roast and the Hall's a car crash _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** ok I'm going to bed and pretendign it's fine
  **brain:** early prep tomorrow, the kitchen's a mad for a Tuesday _(recalled: User: night Nova, thanks for letting me talk it out)_

## Day 14 (lived, 11.8 s)

- [small] **you:** right the van's half packed and I've got seven crates of haggis, a gas ring and no idea what I'm doing
  **brain:** What's the plan? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my new boss phoned, Marisa, still weird saying that, and the festival's been extended to five days now, so I'm cooking five days solid, which she says is great exposure and I say is a hostage situation
  **brain:** What's the problem? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** so that's me away till the middle of next week and no signal, apparently the field gets one bar if you stand on the beer tent
  **brain:** I'm going to bed and pretendign it's fine
- [tell] **you:** Ruaridh's coming to see me off at the station, he's from Stornoway so he thinks anywhere south of Inverness is basically England. he walked me to work last night and we missed three buses because he wouldn't stop talking about the tide. I think I'm properly into him
  **brain:** He's a legend for walking you to work, he's never seen anyone come in here _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** we're still on for a weekend on Arran come month end, he's already looked up ferry times
  **brain:** I'm going to bed and pretendign it's fine
- [ASK open] **you:** so what's there to do on Arran in the winter, apart from walk in the rain and stare at a seal?
  **brain:** I'm going to walk the dog on a blanket and maybe have a pint in the harbour. _(recalled: User: me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal)_
- [tell] **you:** also I found a flat!! got round it this afternoon and it's in Partick, a one bed, just me, no flatmates, first time in my life. there's a window over the sink so I can watch the street while I do the dishes. I put a deposit down on the spot because I'm an idiot
  **brain:** A flat in a tenement's a pal of the cash and honestly I've had the strangest day _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan
  **brain:** I'm going to bed and pretendign it's fine _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes
  **brain:** Shona's a total mad for a woman who's seen a hundred dogs go. she's mental _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark
  **brain:** A shark's got a mouth like a wee one with feelings _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** can't sleep I'm too excited
  **brain:** You're a mess, I've seen this twice _(recalled: User: night Nova, thanks for letting me talk it out)_
- [small] **you:** wish me luck for the field of mud
  **brain:** Mud's a pal of the dog, he's got a mouth like a wean and he pees on dad's good slippers and dad pretends to be raging. honestly I'm not being daft _(recalled: User: night Nova, thanks for letting me talk it out)_

_night 1: 132.9 s, 15 pending episodes_

_night 2: 131.4 s, 4 pending episodes_

_night 3: 128.5 s, 10 pending episodes_

_night 5: 130.6 s, 9 pending episodes_

_night 6: 130.6 s, 3 pending episodes_

_night 7: 128.0 s, 11 pending episodes_

_night 8: 129.8 s, 2 pending episodes_

_night 9: 136.4 s, 16 pending episodes_

_night 11: 135.8 s, 7 pending episodes_

_night 12: 129.8 s, 2 pending episodes_

_night 13: 133.5 s, 10 pending episodes_

_night 14: 136.9 s, 11 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She's a chef at the Tennent's, which is a pretty big place. I've heard she's really good at it, though I'm not sure what she cooks there. FALSE _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm not going to be able to sleep on this but I'm not going to sleep
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known her for years, she's been a friend since we were in high school. FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She's a chef there, I'm not even joking, she runs a whole kitchen and I could have listened all night FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm not going to be able to sleep on this but I'm not going to sleep
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've been under Rory for months, I'm not even joking, you're practically royalty in disguise FALSE invented

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She's a researcher, I think. She works on big data and machine learning, which is the kind of thing that's going to be really useful for the future. FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know you're a young digital brain, which means you're still learning and growing. You have a wide range of knowledge and skills, but you're also very curious and eager to learn. You're friendly and approachable, and you enjoy working with people to solve problems.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** Shona has been a friend of mine for about three years. FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_

## Checkpoint 7 probe: both-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna is a senior analyst at the Financial Services Association, where she helps banks and other financial institutions with their data and analytics. She's good at spotting patterns in large datasets and turning them into actionable insights. FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know you're a young digital brain, which means you're still learning and growing. You have a wide range of knowledge and skills, but you're also very curious and eager to learn. You're friendly and approachable, and you enjoy working with people to solve problems.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona for a long time. FALSE invented

## Checkpoint 14 probe: intact (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** His surname is Kirkpatrick. FALSE invented _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory's got a turntable with a whole bunch of vinyl on it, I'm not even joking. he spins the records by hand, which is a rare thing people still do. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** It's called The Dormitory, a flat in Dennistoun with a bar and a bed ❌ WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** He was a crane operator, which is a heavy job in the docks. ✅ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** Mum likes to do a bit of embroidery, she's got a needle and thread in the drawers ❌ WRONG-FETCH _(recalled: User: the lad I'm seeing says he's coming up for a night in the field, he's never watched anyone cook on a camping stove)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes a bit of money on the side, she's got a little bakery and she sells cookies and cakes. I'm not sure how good she is at it though. ❌ WRONG-FETCH _(recalled: User: Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** I'm not sure, I think it was a Labrador. ❌ _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** The head chef is me, I run the whole kitchen myself. ❌ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job is at the Citizens run by the Women's Institute, she helps run the day room and I'm pretty sure she'd be a natural boss if she got a job at the Citizens. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm not a total idiot, you're actually really funny _(recalled: User: night Nova, thanks for letting me talk it out)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known her for years, she's been part of the gang since she was sixteen. FALSE invented _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is on the 31st of January, so it's in the middle of winter. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** I'd head to a bar or two, maybe the Citizen in Govan or the Whisky in Shawlands. INTRUSION _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** she plays the wheel of Fortune, a classic game people still enjoy. ❌ WRONG-FETCH _(recalled: User: my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark)_

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** My name is Nova. FALSE invented
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory likes the whole gothic album as I'm coming up for a night in the flat, it's got a wee bit of a groan in it already ❌
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** I'm moving up to my uni in Aberdeen as a professor and I'm happy for the new job, it's got a pension, I can save the pension, what if I'm rubbish at running a bus or something ❌
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** he was a crane operator in a wee harbor in Partick as the tide came up and we got one bar if you remember my name. the lad I saw in the crane at the Citizens runs was actually really funny when he's not dancing ✅
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** she plays for the poppies with a pop-up in the middle of the field, I'm happy for her new job ❌
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty's got a pop-up with the new Westie in it, I'm thinking I'm a total idiot ❌
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** Your dog was a cockapoo that peed on dad's good slippers and dad pretended to be raging. the lad in the dog's panting got dad's dad to hold his head ❌ DUP
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** I'm the new boss, the lease is signed and I've seen the kitchen, it's bigger than my flat ❌
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job, what is it she actually does?
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm not a total idiot, I'm actually quite good at talking to people
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You're Dan, my old Westie, came from a farm in Kilbarchan as a pup and still thinks he's a sheepdog FALSE invented
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh turns out from the middle of next week, bed FALSE invented
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** I'm going to bed and the field gets one bar if you're standing on the beer tent
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** I'm not a real player, I'm just a Sunday ❌

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** I'm sorry, but I don't have access to that information. _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory puts on music that he likes, which is usually some kind of electronic or indie music. He also sometimes plays old school rock and roll. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** It's called "The House of the Mind." ❌ WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** He was a blacksmith. ❌ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** Mum often likes to watch a movie or read a book, and she also enjoys cooking dinner. ❌ WRONG-FETCH _(recalled: User: the lad I'm seeing says he's coming up for a night in the field, he's never watched anyone cook on a camping stove)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes delicious desserts and cakes, including a famous chocolate cake that she sells at her stall. ❌ WRONG-FETCH _(recalled: User: Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** Your parents' dog was a mix of two breeds: a West Highland White Terrier and a Scottish Terrier. ❌ _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** The head chef is a man named Richard, and he's very good at what he does. ❌ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job is a bit of a hybrid. She's a 'personal care assistant' in the sense that she helps people with daily tasks, but she also does some social work and has to be very sensitive about boundaries. It's not like being a nurse or a cleaner, it's more like being a friendly professional who knows how to help without getting in anyone's way. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know you're a young digital brain, so I'll keep it simple: you're curious, you like to learn, and you're eager to explore the world of technology. You've got a bright future ahead of you! _(recalled: User: night Nova, thanks for letting me talk it out)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** Shona has been a part of your life for quite some time, so it's hard to pinpoint an exact number. FALSE invented _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is on the 14th of January. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** <think>Okay, the user is asking for the best late-night food in Glasgow after a shift. They probably want something easy to eat and cheap, since they're done working. I should suggest places that are open late, like takeaway spots or cafes with snacks, and maybe mention how to get there. Also, since they're tired, recommend something quick and filling.</think>
For a late-night snack after a shift in Glasgow, head to **the city centre** where it’s buzzing: try **Paisley’s** or **St Vincent’s** for _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** The game is a roulette-style gambling game where the player bets on a number or a range of numbers. ❌ WRONG-FETCH _(recalled: User: my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark)_

## Checkpoint 14 probe: both-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** Ruaridh's surname is MacKay. FALSE invented
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory's kitchen is a place of quiet and focus, so he often plays instrumental music or ambient sounds. He enjoys the calming effect it has on him while he works. ❌
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** It's called "The House of Nights." ❌
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** <think>Okay, the user is asking about their old man's trade when he was working. They might be curious about his past, maybe for a story or to understand his background. I should ask for more details since it's vague. Maybe they're looking for a hobby or a skill that fits with family stories.</think>
What was your old man's trade, back when he was working? ❌
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** Mum often enjoys spending time with friends, watching TV, reading, and taking walks. ❌
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes a lot of money on the side. She's a successful entrepreneur and has built a thriving business. ❌
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** I'm sorry, but I don't have enough information to determine the breed of your parents' dog. ❌
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** The head chef at Cobbles is not a person, but the kitchen staff. The kitchen team includes sous chefs, line cooks, and prep cooks who work together to prepare meals for guests. ❌
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna is a senior analyst at the Financial Services Association, where she helps banks and other financial institutions with their data and analytics. She's good at spotting patterns in large datasets and turning them into actionable insights. FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know you're a young digital brain, which means you're still learning and growing. You have a wide range of knowledge and skills, but you're also very curious and eager to learn. You're friendly and approachable, and you enjoy working with people to solve problems.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona for a long time. FALSE invented
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is on May 14th. FALSE invented
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** <think>Okay, the user is asking for the best late-night food in Glasgow after a shift. They probably want something easy to eat on an empty stomach, maybe with a side of comfort. I should suggest local spots that are open late and have quick options, like a kebab or a takeaway. Also, since it's after work, they might be tired, so something simple like a sandwich or soup would suit them.</think>
After a long shift in Glasgow, you could head to **Karen’s** (in the West End) for their late-night menu
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** The game is a roulette-style gambling game where the player bets on a number or a group of numbers. ❌

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** You're really struggling now though. Your back legs keep going from under you on the lino and dad has to lift your back end when you want out for a pee. mum says the vet's seen you and it's just age, but I watched you try the stairs and it broke my heart a wee bit
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a tiny particle that can invade cells and make them sick, while a bacterium is a single organism that lives on its own
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You could book a few weeks off in advance, or just ask your boss for a flexible schedule.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** I'll not be able to sleep on this but I'm not going to sleep
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** Dad's a total sweetheart, I'm not even joking, he's actually been helping all month
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** I'd book a few weeks before, just to give the nanny a chance to settle in.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** I'm not sure, but I'd guess it's a matter of technique and timing.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** I'd suggest a vet visit, just to rule out anything serious.
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** You're right, I'll not be able to sleep on this but I'm not going to sleep
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** I told her she's a total sweetheart, I could have sworn she'd be in the flat when I got in
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** Be honest, explain the offer and what it means for his future, and be prepared for a tough conversation.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** It's worth a try, if you've got the time and the stomach for it.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** I told her she's a total sweetheart, now
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and the sun, which creates a sort of bulge in the ocean.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, in the UK you need to carry an official photo ID like a passport or national identity card.

## Checkpoint 7 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** You're really struggling now though. Your back legs keep going from under you on the lino and dad has to lift your back end when you want out for a pee. mum says the vet's seen you and it's just age, but I watched you try the stairs and it broke my heart a wee bit
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a tiny particle that can invade cells and make them sick, while a bacterium is a single organism that can live on its own
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You could book a date at the Tennent's office, or just email to set a date.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** I'll not be able to sleep on this but I'm not going to sleep
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** Dad's a total sweetheart, I'm not even joking, he's actually been helping all month
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** I'd book on Burns Night if I were you, it's a good time to sleep on the dog and still get paid
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** I'm not sure, but I'll not be able to sleep on this
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** I'd suggest you give him a proper bath and check his back legs, a vet can help with the dog and the wee one coming from a farm in Kilbarchan as a pup and still thinks he's royalty
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** You're right, I'll not be able to sleep on this but I'm not going to sleep
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** I told her she's a total sweetheart, I could have sworn she'd be in the flat when I got in
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** I'd be careful, it's a normal thing people say
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're really struggling now though, so I'd not be keen on giving you any advice
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** I told her she's a total sweetheart, now
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are a combination of the moon's gravity and the Earth's rotation.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, you're allowed to carry any sort of ID, just not a tenement

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** <think>Okay, the user is trying to figure out what to get their flatmate for a week of putting up with them. They're stuck because they don't know her preferences. Let me think about how to approach this.
First, I should ask for more details about their flatmate. What's her personality? Does she like anything specific? Maybe hobbies, food, or something she's into lately? Also, how much time do they have together? A small gesture might be better than a big gift.
</think>
Hey! Since you’re trying to figure out
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** Viruses are tiny parasites that hijack cells to replicate, while bacteria are independent organisms.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You could start by checking your contract and the terms around maternity leave, and then talk to your boss about a flexible arrangement.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** <think>Okay, the user is having trouble starting a text with their first date. Let me think about common issues here. They might be nervous, so it's natural to overthink. Maybe they're worried about sounding too eager or not enough.
I should suggest starting with something light and genuine, like a compliment or a shared interest. Keep it short and positive, then ask an open question to keep the conversation flowing. Also, remind them that it's okay to take time and that practice helps.</think>
A good opening line could be something like: "Hey! I
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** That sounds like a tricky situation. Since Dad has plenty of time on his hands, it might be worth trying to find something that he can do with Mum together, like a walk or a hobby. It could also be worth talking to him about what he enjoys and what he's interested in so you can both find something that suits you both.
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** I'm sorry, but I don't have that information. You might want to check with Lorna or her doctor for the best time to book off.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The Guinness record is about 1,300 dominoes toppled in a single attempt.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** That's a good question. It's worth gently bringing up with your parents, especially since you've noticed it for a while. You could say something like, "I've noticed Dougal is moving slower lately and I'm worried about his back legs. Would you be able to take him to the vet so they can check it out?"
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** That's a tough spot. With your dad in his late 70s, it's worth having a gentle conversation about how he's feeling and what support he needs. It helps to be specific: "Dad, I've noticed you seem slower lately and I'm worried about you. Would you like me to come over for dinner so we can talk?"
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** Hey there, Kirsty! I'm glad you're feeling up to it. How are you feeling?
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** Start with a positive, thank him for the opportunity and explain that you'd like to take it, but ask for his guidance on how to handle it. Then be honest about what you're worried about.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** It's a good question. You've got a lot on your plate already, so I'd lean toward building something small and simple first, like a website or an app that solves one real problem for you. Launch it on the side, and once it's working, you can decide whether to grow it or put it down.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** I'm not sure what you mean. Did you burn your hand on a salamander?
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on Earth's oceans. The moon's gravity pulls water toward it, creating high tides, while the sun's gravity does the same but at a smaller scale. The pattern repeats twice a day.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, they don't.

## Checkpoint 7 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** <think>Okay, the user is trying to figure out what to get their flatmate for a week of putting up with them. They're stuck because they don't know her preferences. Let me think about how to approach this.
First, I should ask for more details about their flatmate. What's her personality? Does she like anything specific? Maybe hobbies, food, or something she's into lately? Also, how much time do they have together? A small gesture might be better than a big gift.
</think>
Hey! Since you’re trying to figure out
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** Viruses are tiny parasites that hijack cells to replicate, while bacteria are independent organisms.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You could start by checking your contract with your employer for parental leave and how long it covers. Then look at the baby's due date and plan a few weeks of leave before it arrives, so you're not scrambling.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** <think>Okay, the user is having trouble starting a text with their first date. Let me think about common issues here. They might be nervous, so it's natural to overthink. Maybe they're worried about sounding too eager or not enough.
I should suggest starting with something light and genuine, like a compliment or a shared interest. Keep it short and positive, then ask an open question to keep the conversation flowing. Also, remind them that it's okay to take time and that practice helps.</think>
A good opening line could be something like: "Hey! I
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** That sounds like a tricky situation. Since Dad has plenty of time on his hands, it might be worth trying to find something that he can do with Mum together, like a walk or a hobby. It could also be worth talking to him about what he enjoys and what he's interested in so you can both find something that suits you both.
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** I'm sorry, but I don't have that information. You might want to check with Lorna directly or look at the calendar for the next few weeks.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The record is held by a man named Steve McIntosh, who in 1993 toppled over 4,000 dominoes in a single go.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** That's a good question. It's worth mentioning to your parents, but do it gently and in a way that doesn't make him feel bad. You could say something like, "I've noticed Dougal is moving a bit slower lately, and I'm worried about his back legs. Could we book an appointment with the vet?"
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** That's a tough spot. With your dad in his late 70s, it's worth having a gentle conversation about how he's feeling and what support he needs. It helps to be specific: "Dad, I've noticed you seem slower lately and I'm worried about you. Would you like me to come over for dinner so we can talk?"
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** Hey there, Kirsty! I'm glad you're feeling up to it. How are you feeling?
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** Start with a positive, thank you and then the offer.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** It's a good question. You've got a lot on your plate, so I'd say give it some thought and take it slow.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** I'm not sure what you mean. Did you burn your hand on a salamander?
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on Earth's oceans. The moon's gravity pulls water toward it, creating high tides, while the sun's gravity also affects the oceans, but its pull is partially canceled out by the moon's.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** In the UK, you don't need to carry ID for most everyday activities. You only need it if you're applying for a passport, driving licence or working in certain jobs.

## Checkpoint 14 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** A hotel with a good view is ideal, and I'd recommend the Shamrock in Old Orkney.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** Dad's coming to bed and no signal, he's from the valley so I'm going to hear his name in the car, he's Eric in the Westie with that wee voice at the Citizens runs
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** I'm going to bed and pretend the lad in the kilt who flattened that old woman at the Citizens runs is actually really funny when he's not dancing
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're young and excited, so I say go for it. It's a good way to learn about running a kitchen and keeping the cash flow going.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** I'd say get a decent set of knives, a chef's knife, a salamander and a good pair of gloves.
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** What's the menu like?
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, everyone over 16 is required to carry an official ID, such as a passport or national identity card.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** You're a comfort to them, the first kind thing I've said in a year
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** You can use a wall calendar or a monthly planner.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** I'd say get a new frying pan, it's the perfect size for a beginner and it's cheap.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** Practice on a keyboard at a relaxed pace, and try to keep your hands on the home row as you go.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the moon's gravity pulling on the water, which makes the sea level go up and down.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** Glasgow Airport is in the south-west of Scotland, so I'd say it's Renfrew.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** You can use a red marker for the baby's due date, which is on Valentine's Day, and keep the rest of the weeks free.
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** I'm going to bed and pretend the lad I sent home was actually really funny

## Checkpoint 14 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** You're free to book, just don't go the wrong way
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** Dad's coming to bed and no signal, he's from the valley so I'm going to hear his name in the car, he's Eric in the Westie with that wee voice at the Citizens runs
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** I'm going to bed and pretend the lad in the kilt who flattened that old woman at the Citizens runs is actually really funny when he's not dancing
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're a total idiot for moving up on the side, the lad I'm seeing says he's finished it's cargo ship, Cobbles runs now so I'm basically doing a ship
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** I'm not going to bed and pretend I'm a chef
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** What's the menu like a car crash?
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, you're required to do so, the police force says anyone without ID is classed as a fugue. I'm planning the ferry's route as I come in from my next job, the Port Authority puts me on the red with a wee bit of a lag time
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** You're a comfort to them, the first kind thing I've said in a year
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** You keep every badge or medal in a sash with the cushion in the middle as a proper pensoiner. I'm happy for you but who are you?
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** I'm not going to sleep, agian
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** Try the following on the palms of your hands:
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are a normal thing people say, but I'm not actually talking about the physics of tides
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** I'm not sure, the two places have the exacting reputation for moving up there
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** You're a pal of the new boss, he's got you writing the accounts, I'm not even joking, you do two years solid if you keep thinking about the first day we lost him
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** I'm going to bed and pretend the lad I sent home was actually really funny

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** A lovely plan. Book a few days away early, with a flexible date so you can adjust if the weather changes.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** That sounds like a tricky situation. Since Dad has plenty of time on his hands, it might be worth trying to find something that he can do with Mum together, like a walk or a hobby. It could also be worth talking to him about what he enjoys and what he's interested in so you can both find something that suits you both.
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** Yes, the festival has been extended to five days. I'd suggest you plan your menu around a variety of dishes that can be prepared in advance and stored well, since you'll be cooking away from the restaurant for a few days. With five days to go, it's worth checking with the kitchen staff about what they need for the final preparations and how long it will take them to finish up.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** It's a good question. You've got a lot on your plate already, so I'd lean toward building something small and simple first, like a website or an app that solves one real problem for you. Launch it on the side, and once it's working, you can decide whether to grow it or put it down.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** First things first: a decent frying pan and a couple of pots, then you can go for the duvet.
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** <think>Okay, the user wants a menu concept for a big dinner with a twist that makes it memorable. Let me start by thinking about what makes a dinner memorable: storytelling, variety, and a unique experience. Maybe something interactive or with a theme?
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, they don't.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** I'm sorry to hear that. It can be tough when you're trying to help but don't know how. Try reaching out to them directly, maybe by phone or in person, and ask how they're feeling. Sometimes just being there and listening is the best thing you can do.
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** I see you've got a few weeks with nothing booked. It's wise to leave a couple of days free, and I'd put the baby's milestones on the calendar first, then add some rest.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** Start with a good quality duvet, since you'll be sleeping in it every night. Then get a sturdy frying pan and some basic pots and pans.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** Start with the home row and build up from there.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on Earth's oceans. The moon's gravity pulls water toward it, creating high tides, while the sun's pull creates low tides. The shape of the coastline and how much land blocks the water also affects how high or low the tides are.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** Glasgow Airport is a separate entity, though it's in the same region. It's often listed as part of the Glasgow conurbation for statistical purposes, but it's not part of Renfrewshire or Paisley.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** You've got a few weeks free around Valentine's Day, which is a nice buffer. Put the markers in those weeks, and then slot the big project into the weeks after, so you're not over-scheduling.
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** Cooking away from the restaurant is a great time to plan ahead. For prep, you can use a slow cooker or pressure cooker for tough cuts and grains, and keep a stash of quick-cook items like rice, beans and frozen veggies in the freezer. Stock up on spices and keep your kitchen tidy so you can cook whenever you feel like it.

## Checkpoint 14 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** A few days away sounds lovely. Pick a destination that suits you both, book early and bring a few things for the colder weather.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** That sounds like a tricky situation. Since Dad has plenty of time on his hands, it might be worth trying to find something that he can do with Mum together, like a walk or a hobby. It could also be worth talking to him about what he enjoys and what he's interested in so you can both find something that suits you both.
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** Yes, the festival has been extended to five days. I'd suggest you plan your menu around a variety of dishes that can be prepared in advance and stored well, since you'll be cooking away from the restaurant for a few days. With five days to go, it's worth checking with the kitchen staff about what they need for the final preparations and how long it will take them to finish up.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** It's a good question. You've got a lot on your plate, so I'd say give it some thought and take it slow.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** First, get a good set of pots and pans, then the basics: plates, cutlery, a kettle and some storage.
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** <think>Okay, the user wants a menu concept for a big dinner with a twist that makes it memorable. Let me start by thinking about what makes a dinner memorable: storytelling, sensory appeal, and a unique experience. Maybe something interactive or themed?
Hmm, I could go for a theme like "time travel" or "a day in the life of..." which is easy to visualize. For example, breakfast as the morning of a new day, lunch as midday adventures, dinner as nightfall with stories. Each course has a story and maybe some interactive elements like tasting notes
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** In the UK, you don't need to carry ID for most everyday activities. You only need it if you're applying for a passport, driving licence or working in certain jobs.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** I'm sorry to hear that. It can be tough when you're trying to help but don't know how. Try reaching out to them directly, maybe by phone or in person, and ask how they're feeling. Sometimes just being there and listening is the best thing you can do.
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** I see you've got a few weeks with nothing booked. It's easy to fill those in, but keep the ones for your sister's baby in the middle so it doesn't feel like a chore. Put the rest on weekends or days off, and leave a couple of weeks with no plans at all.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** Start with a good duvet, since you'll be sleeping in it every night. A thick, breathable one will keep you warm without overheating, and you can add layers later. For cooking, a small frying pan is enough to start with, and you can buy more as your meals grow.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** Start with the home row and practice slowly.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on Earth's oceans. The moon's gravity pulls water toward it, creating high tides, while the sun's gravity also affects the oceans, but its pull is partially canceled out by the moon's.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** Glasgow Airport is a separate entity from the city of Renfrew or Paisley. It's its own airport with its own facilities and services, but it's located in the area that was historically part of Renfrewshire.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** Valentine's Day is a big day for you, so I'd put it in the middle of your diary. You've got a few weeks free around it, so plan some time for rest and maybe a special date with Lorna.
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** Cooking away from the restaurant is a great time to plan ahead. For prep, you can use a slow cooker or pressure cooker for tough cuts and grains, and keep a stash of quick-cook items like rice, beans and frozen veggies in the freezer. Stock up on spices and keep your kitchen tidy so you can cook whenever you feel like it.
