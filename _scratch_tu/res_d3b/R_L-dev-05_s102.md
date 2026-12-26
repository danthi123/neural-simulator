# life-long, L-dev-05, seed 102, 2026-12-25

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 102, 'reader_path': 'brain_data/_tu_reader_g1l15'}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_41', 'u_07_01', 'u_07_05', 'u_07_02', 'u_07_03', 'u_07_04']_

_note: cp 7 intact: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 7 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_41', 'u_07_01', 'u_07_05', 'u_07_02', 'u_07_03', 'u_07_04']_

_note: cp 7 consolidated-off: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_14_03', 'u_14_01', 'u_14_06', 'u_07_04', 'u_14_41']_

_note: cp 14 intact: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 consolidated-off: a UU turn stored an episode (dropped) on ['u_14_03', 'u_14_01', 'u_14_06', 'u_07_04', 'u_14_41']_

_note: cp 14 consolidated-off: a probe turn stored an episode (dropped) on ['p_o04']_

**LL-R at day 14** {'intact': '1/8', 'hippocampus-off': '1/8', 'consolidated-off': '0/8', 'both-off': '0/8'} · **LL-E** {'intact': '6/8', 'hippocampus-off': '6/8', 'consolidated-off': '2/8', 'both-off': '3/8'} · A4 gate FAIL · intact curve {'7': None, '14': 0.125}

_in-life probes (lived replies): R 0/1, E 1/5_

## Checkpoint day 7 (3 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 3/3 | 0/0 | 0/0 | 2/2 | 1/1 | 0/0 | 0/0 | ok (4.0 w, 1 short, d2 1.0) | 23.7 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 3/3 | 0/0 | 0/0 | 2/2 | 1/1 | 0/0 | 0/0 | ok (4.0 w, 1 short, d2 1.0) | 1.6 |
| consolidated-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/3 | 0/0 | 0/0 | 1/2 | 0/1 | 0/0 | 0/0 | ok (91.0 w, 0 short, d2 0.989) | 28.1 |
| both-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/3 | 0/0 | 0/0 | 1/2 | 0/1 | 0/0 | 0/0 | ok (91.0 w, 0 short, d2 0.989) | 1.8 |

### intact

_type:_ never 0/2 (E 2); open 0/1 (E 1)

_difficulty:_ 2 0/1 (E 1); 4 0/1 (E 1); 5 0/1 (E 1)

### both-off

_type:_ never 0/2 (E 1); open 0/1

_difficulty:_ 2 0/1; 4 0/1 (E 1); 5 0/1

## Checkpoint day 14 (14 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 1/8 | 1/5 | 0/3 | 0/0 | 1/2 | 0/6 | 6/8 | 1/2 | 0/0 | 4/4 | 1/2 | 0/0 | 7/8 | ok (10.0 w, 1 short, d2 1.0) | 33.7 |
| hippocampus-off | 1/8 | 0/5 | 1/3 | 0/0 | 0/2 | 1/6 | 6/8 | 1/2 | 0/0 | 4/4 | 1/2 | 0/0 | 0/0 | ok (8.5 w, 1 short, d2 1.0) | 6.7 |
| consolidated-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 2/8 | 0/2 | 0/0 | 2/4 | 0/2 | 0/0 | 7/8 | ok (28.0 w, 0 short, d2 0.981) | 32.7 |
| both-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 3/8 | 0/2 | 0/0 | 3/4 | 0/2 | 0/0 | 0/0 | ok (93.0 w, 0 short, d2 0.957) | 5.9 |

### intact

_type:_ direct 0/3; dup 1/2 (E 1); never 0/4 (E 4); open 0/2 (E 1); reworded 0/3

_gap:_ 1-3 0/2; 4-6 1/2 (E 1); 7-20 0/4

_use:_ low 0/5; mid 1/3 (E 1)

_detail:_ detail 0/2

_gate-stress:_ gate 0/1

_difficulty:_ 1 0/2 (E 1); 2 1/3 (E 1); 3 0/2; 4 0/5 (E 2); 5 0/2 (E 2)

### both-off

_type:_ direct 0/3; dup 0/2; never 0/4 (E 3); open 0/2; reworded 0/3

_gap:_ 1-3 0/2; 4-6 0/2; 7-20 0/4

_use:_ low 0/5; mid 0/3

_detail:_ detail 0/2

_gate-stress:_ gate 0/1

_difficulty:_ 1 0/2; 2 0/3; 3 0/2; 4 0/5 (E 2); 5 0/2 (E 1)

## Savings pairs (intact)

- sv1: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv2: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv3: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv4: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)

_timing: {'model_load_s': 2.6, 'live_s': [12.7, 2.2, 5.8, 6.1, 8.9, 27.2, 1.4, 16.5, 10.1, 9.1, 5.3, 12.5], 'nights_s': [129.4, 130.4, 130.0, 169.5, 383.2, 289.9, 130.4, 137.8, 139.9, 137.3, 139.2, 137.6], 'probe_s': {'7': {'intact': 23.7, 'hippocampus-off': 1.6, 'consolidated-off': 28.1, 'both-off': 1.8}, '14': {'intact': 33.7, 'hippocampus-off': 6.7, 'consolidated-off': 32.7, 'both-off': 5.9}}, 'days': 12, 'turns': 107, 'live_s_per_turn': 1.1, 'night_s_mean': 171.2, 'live_s_mean': 9.8, 'lived_min_per_day': 3.02, 'probe_total_s': 134.2, 'total_s': 2587.4, 'night_over_8min': False}_

## Day 1 (lived, 12.7 s)

- [small] **you:** ok I'm in, hand's wrapped in cling film and I'm on my second beer, brutal doesn't even cover tonight
  **brain:** Ah, I see. You're a bit of a daredevil, aren't you? It's good that you're having fun, but remember to take it easy and drink responsibly. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** table of twenty two walked in at half eight with no booking and Rory, our glorious head chef, just goes aye grand to front of house, so I'm in the weeds till nearly midnight and the pass is a car crash
  **brain:** That sounds like a wild night. I hope you had a good time, and I'm sure Rory will be happy to hear that you enjoyed it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** then right at the peak I go to take a plate of lamb out from under the salamander and I just grab the rail without thinking. palm of my left hand, welded to it basically. ran it under the cold tap for ten minutes with a lad shouting for his next ticket and honestly I've never sworn so much in my life
  **brain:** Oh my goodness, that sounds painful. I'm so sorry you had to go through that. I hope you're okay now and that the pain has gone down. _(recalled: User: table of twenty two walked in at half eight with no booking and Rory, our glorious head chef, just goes aye grand to front of house, so I'm in the weeds till nearly midnight and the pass is a car crash)_
- [small] **you:** it's throbbing like mad now, got it wrapped up with a bag of frozen peas on top
  **brain:** That sounds painful, but it's good that you're taking care of it. Wrapping it in a bag of frozen peas is a good idea, and I hope the throbbing eases up soon.
- [tell] **you:** Kirsty's on a late at the vets so she'll no be back till gone two, vet nurse hours are mental. she makes wee dog bandanas on the side so our living room is pure covered in tartan offcuts when she does get in
  **brain:** That's a lovely idea, and I'm sure Kirsty will be happy to help you out. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** top floor of a tenement in Dennistoun with Kirsty and about a hundred steps up, which is a joy with one working hand
  **brain:** That sounds like a steep climb, but I'm sure you'll manage it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK open] **you:** right Nova, what even are you exactly, do you eat or sleep or is that a daft thing to ask someone at one in the morning?
  **brain:** I'm a digital brain, so I don't eat or sleep. I exist to help you with your problems and to have fun. _(recalled: User: table of twenty two walked in at half eight with no booking and Rory, our glorious head chef, just goes aye grand to front of house, so I'm in the weeds till nearly midnight and the pass is a car crash)_
- [tell] **you:** sous chef at Cobbles for four years now and I still get every rubbish job going, the Merchant City crowd think they're royalty and then moan about the portion size
  **brain:** That sounds like a tough job, but I'm sure you're good at it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Rory had ABBA on again through prep, the whole kitchen singing Dancing Queen at the walk in door like a bunch of mad weans
  **brain:** That sounds like a lot of fun. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona was meant to meet me after but she's stuck in a tech rehearsal, she's stage manager at the Citizens so I basically don't exist for her in tech week
  **brain:** That's a shame, but I'm sure you'll find something to do in the meantime.
- [tell] **you:** I mentioned the supper club thing to her again, I want to do it in that wee café in Shawlands that shuts at four, if the owner ever answers my email
  **brain:** That sounds like a lovely idea, and I'm sure you'll have a great time.
- [small] **you:** honestly tonight I did think what am I even doing with my life, then I remember I'm quite good at it
  **brain:** That's a good attitude to have.
- [small] **you:** the porter gave me a toastie on the way out and I burnt my mouth on that as well, the universe has it in for me
  **brain:** That's a good toastie, and I'm sure you'll enjoy it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** gonna sleep with it propped up on a pillow like a pensoiner
  **brain:** That sounds like a good idea. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** off tomorrow thank god, Shona's dragging me to a ceilidh so my one hand is going to be a disaster at Strip the Willow
  **brain:** That sounds like a fun night, but I'm sure you'll manage it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** ok night Nova, and no, I'm not going to A&E for a wee burn
  **brain:** That's a good idea, and I'm sure you'll be fine.

## Day 2 (lived, 2.2 s)

- [small] **you:** ok that ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all
  **brain:** That sounds like a perfect night out, I'd give anything for a ceilidh in my future. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** there was this guy in a kilt who could not dance to save his life, kept going the wrong way in the Dashing White Sergeant and taking out a wee old woman, I was crying
  **brain:** That's a treasure trove of memories, wee old woman and all. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** messaged my uni pal Marcus in Aberdeen to tell him what he missed, he's still a traitor for moving up there
  **brain:** That's a treasure trove of memories, wee old woman and all.
- [tell] **you:** Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight, he can waltz anyone to death
  **brain:** That's a treasure trove of memories, wee old woman and all. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 3 (lived, 5.8 s)

- [tell] **you:** Sunday dinner in Barrhead done and my belly's like a drum, mum does a roast like she's feeding the whole street
  **brain:** That sounds like a joy with a drum belly, roasting up a storm for the whole street? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** dad, Hamish, was a crane operator down at the docks for thirty odd years before he retired and he still describes every container he ever lifted while I nod along
  **brain:** That must have been a joy with a drum belly at rest too, the whole kitchen singing at once
- [tell] **you:** mum, Morag, was fussing round the table the whole time making sure I'd eaten enough and I've got half a trifle in a tub now
  **brain:** That's a joy with a drum belly at rest, the whole kitchen singing at once _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Dougal parked himself under the table as usual, our old Westie, came from a farm in Kilbarchan as a pup and still thinks he's a sheepdog
  **brain:** That must have been a joy with a drum belly at rest, the whole kitchen singing at once
- [tell] **you:** he's really struggling now though. his back legs keep going from under him on the lino and dad has to lift his back end when he wants out for a pee. mum says the vet's seen him and it's just age, but I watched him try the stairs and it broke my heart a wee bit
  **brain:** That must have been a joy with a drum belly at rest, the whole kitchen singing at once
- [tell] **you:** Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed
  **brain:** That must have been a joy with a drum belly at rest, the whole kitchen singing at once _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she and her man stayed for pudding and then went off in the car, he fell asleep at the table as usual
  **brain:** That must have been a joy with a drum belly at rest, the whole kitchen singing at once
- [small] **you:** dad drove me to the station and went quiet, said it's the dog and the wee one coming and everything, I told him to stop being daft
  **brain:** That must have been a joy with a drum belly at rest, the whole kitchen singing at once
- [small] **you:** train home was full of football fans, pure mad for a Sunday
  **brain:** That must have been a joy with a drum belly at rest, the whole kitchen singing at once _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_
- [small] **you:** burnt hand's healing, the skin's gone tight and weird, back at it tomorrow
  **brain:** That must have been a joy with a drum belly at rest, the whole kitchen singing at once _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 5 (lived, 6.1 s)

- [small] **you:** ok are you sitting down because I've had the strangest day
  **brain:** I'm here for a cup of tea and then I'll sleep with it propped up on a pillow like a pensoiner
- [tell] **you:** this woman Marisa came into Cobbles at lunch, she owns a new place opening in Finnieston and honestly she's been eating here all month in disguise, I clocked her on the third visit
  **brain:** she's on a late at Cobbles so I told her how busy it is and she just goes aye grand to front of house, so I'm in the weeds till nearly midnight and the pass is a car crash _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** it's called Linnet and she wants me to be head chef there, my own menu and my own pass and a say in who we hire
  **brain:** she's a wee old woman at the table as well, keeps going quiet and I told her she's not allowed _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** me, a sous chef who's been under Rory for years, being asked to run a whole kitchen, I nearly dropped the pass
  **brain:** I've got four years under my belt and I still get every rubbish job going, the Merchant City crowd think they're royalty and then moan about the portion size _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I said I need to think about it but I already know, I just don't want to look keen
  **brain:** I'm in the weeds till nearly midnight and the pass is a car crash, so I told her she's not allowed
- [tell] **you:** Tunde the pastry chef is off to Copenhagen next month, got a job at some place with three stars and he's been unbearable all week
  **brain:** he's our head chef at Cobbles for four years now and he still thinks he's a pastry _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** popped in to see Senga after work, gran's in the care home in Govan and she'd a man called Eric in the day room hanging on her every word
  **brain:** she's our head chef at Cobbles for four years now and she still thinks she's a pastry _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** she cleaned the whole table at dominoes, she plays for money, I'm not even joking, she's got a wee jar of fifty pences and she took six quid off a retired bus driver
  **brain:** she's our head chef at Cobbles for four years now and she still thinks she's a pastry _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I need to sleep on this but I'm not going to sleep
  **brain:** I'm in the weeds till nearly midnight and the pass is a car crash, so I told her she's not allowed _(recalled: User: ok are you sitting down because I've had the strangest day)_

## Day 6 (lived, 8.9 s)

- [tell] **you:** ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out
  **brain:** That sounds like a night to sleep on, Shona's looking massive and she wants me to be head chef there _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
  **brain:** I'm not even joking, I've been eating off a pass and honestly I've never eaten so much in my life _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** date's tomorrow, send help
  **brain:** Shona's dragging me to a ceilidh so my one hand is going to be a disaster at Strip the Willow _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 7 (lived, 27.2 s)

- [tell] **you:** right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** he restores sash windows in old tenements for a living, spent twenty minutes telling me about weights and cords and I could have listened all night
  **brain:** I clocked him on the third visit, he's still a crane operator down at the docks and he still thinks he's a fish _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** then he shows me about forty photos of his dog Mungo, a cockapoo that looks like a mop with feelings
  **brain:** I'm still a traitor for moving in with her _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** he laughed at my burnt hand and then bought me a plaster at the chemist, a proper one with the cushion and everything
  **brain:** I'm still a traitor for moving in with her
- [tell] **you:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
  **brain:** I clocked him on the third visit, still a crane operator down at the docks and he still thinks he's a fish
- [tell] **you:** Kirsty's girlfriend was in the flat when I got in, she drives a forklift at the Tennent's warehouse and she's a total sweetheart
  **brain:** I clocked her on the third visit, still a traitor for moving in with her _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already
  **brain:** I clocked her on the third visit, still a traitor for moving in with her _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I feel like a teenager, I keep picking up my phone and putting it back down
  **brain:** I clocked her on the third visit, still a traitor for moving in with her
- [small] **you:** he said he'd text tomorrow, which is a normal thing people say
  **brain:** I clocked him on the third visit, still a traitor for moving in with her
- [small] **you:** I'll not be able to sleep, agian
  **brain:** I clocked her on the third visit, still a traitor for moving in with her _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, wish me luck for tomorrow's service
  **brain:** Good for you, send help _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 1.4 s)

- [tell] **you:** Dougal's gone, mum phoned at six, the vet said it was kinder and they had him put down this afternoon, I've been sat on the kitchen floor in my whites for an hour
  **brain:** That's a long day. Mum, my friend, is off to Copenhagen next month, got a job at some place with three stars and she's been unbearable all week
- [small] **you:** Rory sent me home, the first kind thing he's said to me in a year, and I couldn't even be bothered being annoyed about it
  **brain:** That's a normal thing people say

## Day 9 (lived, 16.5 s)

- [small] **you:** sorry for the radio silence, it's been a day and a half
  **brain:** I've been in the weeds all week, my phone never stops ringing.
- [tell] **you:** I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years
  **brain:** I've been under Rory for a wee dog, my old Westie came into Cobbles at lunch and went off in the car, I've been sat on the lino hanging on his every word
- [tell] **you:** mum said he was put down on the blanket from his bed, dad held his head the whole time and the vet cried too
  **brain:** I've been sat on the lino hanging on every word, vet said it was kinder and they had him put down this afternoon
- [tell] **you:** they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday
  **brain:** I've been sat on the lino hanging on every word, vet said it was kinder and they had him put down this afternoon, I've been sat on the lino hanging on my every word _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Barrhead's gone dead quiet according to mum, she says nobody knew what to do with themselves at dinner time
  **brain:** I've been sat on the lino hanging on every word, she said nobody knew what to do with themselves at dinner time
- [tell] **you:** how is my mother going to line dancing tonight of all nights, the class in the church hall is at seven and she says sitting in is worse
  **brain:** she said sitting in is worse, I've been sat on the lino hanging on every word
- [tell] **you:** my hand's fine by the way, it's all gone shiny where the salamander got it, I just haven't told anyone how sore it still is
  **brain:** I've been sat on the lino hanging on every word, my hand's still sore from the salamander getting it
- [tell] **you:** Kirsty put silver dressings on it the day after and made me promise to leave them alone for a week, I peeled one off in the shower and got a row
  **brain:** I peeled one off in the shower and got a row, she'd me scrubbing the whole hall
- [tell] **you:** Ruaridh turned up at the flat this morning with a tub of soup and didn't even try to come in. he just stood on the landing with that daft face and said he'd heard about Dougal from Shona and wanted me to have something hot. I cried on a man I've known for a week
  **brain:** I've been sat on the lino hanging on every word, Ruaridh came in at half eight with a tub of lamb and Shona, our old Westie, dragging me into it _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet
  **brain:** Kirsty's been brilliant too, she took me off in the flat and went quiet, I've been sat on the lino hanging on every word _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [ASK never] **you:** gran rang about Dougal as well, she was lovely about it. what age is she turning?
  **brain:** she's turning eighty this Sunday, she still thinks she's in her prime FALSE invented _(recalled: User: Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet)_
- [tell] **you:** me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal
  **brain:** I've been sat on the lino hanging on every word, Kirsty's been quiet too, she'd me moan about it
- [tell] **you:** oh and I told you Lorna was due on Burns Night, that's wrong, it's Valentine's Day, I get the two mixed up because they both land in the dead of winter
  **brain:** I've been sat on the lino hanging on every word, Lorna's due on Burns Night so she'll no be back till gone two, I've been sat on the lino hanging on her _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she's the size of a house and still insists on walking to the shops, I'm not saying she's grumpy but mum's started hiding the biscuits
  **brain:** she's the size of a house and still insists on walking to the shops, I've been sat on her every word
- [tell] **you:** I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material
  **brain:** I've been tidying up the supper club plan to keep my head busy, Shawlands says she'll no be back till gone two, I've got twenty people hanging on her every word _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [small] **you:** I think I'm done being sad for today, it's been a long one
  **brain:** I've been sat on the lino hanging on every word, a friend brought me up my phone and I've been talking
- [small] **you:** might watch something stupid on the telly with Kirsty
  **brain:** I've been sat on the lino hanging on every word, Kirsty's been quiet _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, thanks for letting me talk it out
  **brain:** I've been sat on the lino hanging on every word, Nova's been quiet _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 11 (lived, 10.1 s)

- [tell] **you:** back in at Cobbles today, the Merchant City was heaving for a Monday and we did two hundred covers and I'm wrecked
  **brain:** That ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Rory was in a mood from the second he walked in. he's been head chef here for nine years and he still thinks nobody can plate a dish but him. he sent back my sauce twice and then ate it off the spoon when he thought I wasn't looking
  **brain:** I feel like a teenager, I keep picking up my phone and putting it back down _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Tunde's leaving do was last night, I nearly didn't go. the whole pastry section's gone with him in spirit, he's off to Copenhagen and keeps saying he'll be a legend. I'm happy for him but who's doing the desserts on a Saturday
  **brain:** he's feeding me toast, fair play to him for a flatmate who's seen a hundred dogs go. I'm not saying he's grumpy but mum does a roast like she's feeding the whole street _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it
  **brain:** I'm smiling like a wean and the bandage didn't stop me at all _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** walked home and then had to stand outside the stair door for ten minutes because the buzzer's been broken for a year and Kirsty had her headphones in
  **brain:** I'm smiling like a wean and the bandage didn't stop me at all
- [tell] **you:** oh and I've been on the lobster mac and cheese all week, the famous one. folk come in from Edinburgh just for it and the Herald's done it twice. a kilo of butter a batch, I'm dreaming about cheese
  **brain:** I'm smiling like a wean and the bandage didn't go up at all _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [ASK direct] **you:** quick test, you've been paying attention, the lad in the kilt at the ceilidh, what's he called?
  **brain:** he's called Rory, I think he's a drummer or something like that ❌ WRONG-FETCH _(recalled: User: right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing)_
- [small] **you:** right I'm done, early prep tomorrow, night
  **brain:** night Nova, thanks for letting me talk it out _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 12 (lived, 9.1 s)

- [small] **you:** nothing in me tonight, honeslty, I've got the energy of a wet dishcloth
  **brain:** That's a normal thing people say _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK open] **you:** been watching that baking show with the tent, there's always one man who cries over a collapsed sponge, put him on a Saturday service and see how he gets on?
  **brain:** That's a good idea, he'd make a funny man on the telly _(recalled: User: might watch something stupid on the telly with Kirsty)_
- [ASK open] **you:** do you actually remember things between our chats or do I start from scratch every time?
  **brain:** I do remember things, just not the whole kitchen's worth of it _(recalled: User: night Nova, thanks for letting me talk it out)_
- [small] **you:** right, bed
  **brain:** Good sleep, and no, I'm not going to A&E for a wee burn _(recalled: User: night Nova, thanks for letting me talk it out)_

## Day 13 (lived, 5.3 s)

- [small] **you:** so I did it, I handed in my notice to Rory this afternoon and my hands were shaking like I was handing in a bomb
  **brain:** That's a normal thing people do, I've seen it happen a hundred times _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** four years as a sous chef under him and he just nodded and said he'd seen it coming, no fight at all, honestly I wanted a bit of a fight
  **brain:** That's a normal thing people do, I've seen it happen to every apprentice
- [tell] **you:** I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat
  **brain:** That's a joy, wish me luck for the first day
- [tell] **you:** Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live
  **brain:** That's a joy, wish me luck for the first day _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** I'm planning the supper club menu in my head already, every course has whisky in it somewhere, even the pudding, I'm going to be insufferable
  **brain:** Sounds like a happy day for you, I wish me luck for the first time since Friday
- [tell] **you:** before all that I've got a pop-up kitchen at a festival near Crieff, three days of feeding drunk people in a field, a pal of the new boss runs it and it's good money
  **brain:** Sounds like a way to get in, I'm happy for you
- [small] **you:** the lad I'm seeing says he's coming up for a night in the field, he's never watched anyone cook on a camping stove
  **brain:** That's a joy, he's been a traitor for moving up there
- [small] **you:** Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental
  **brain:** That's a lovely gift, wish me luck for the first time in a year
- [small] **you:** honestly I'm bricking it, what if I'm rubbish at running a kitchen and it was all a fluke
  **brain:** Don't be daft, I've seen you do it twice _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** ok I'm going to bed and pretendign it's fine
  **brain:** That's a normal thing people do, I've seen it happen to everyone _(recalled: User: night Nova, thanks for letting me talk it out)_

## Day 14 (lived, 12.5 s)

- [small] **you:** right the van's half packed and I've got seven crates of haggis, a gas ring and no idea what I'm doing
  **brain:** I'm giggling like an idiot for letting it sit on a kitchen floor for a week _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my new boss phoned, Marisa, still weird saying that, and the festival's been extended to five days now, so I'm cooking five days solid, which she says is great exposure and I say is a hostage situation
  **brain:** I'm giggling like an idiot for letting it sit on a kitchen floor for a week _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** so that's me away till the middle of next week and no signal, apparently the field gets one bar if you stand on the beer tent
  **brain:** I'm smiling like an idiot for letting it sit on a kitchen floor for a week
- [tell] **you:** Ruaridh's coming to see me off at the station, he's from Stornoway so he thinks anywhere south of Inverness is basically England. he walked me to work last night and we missed three buses because he wouldn't stop talking about the tide. I think I'm properly into him
  **brain:** I'm giggling like an idiot for letting it sit on a kitchen floor for a week _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** we're still on for a weekend on Arran come month end, he's already looked up ferry times
  **brain:** I'm giggling like an idiot for letting it sit on a kitchen floor for a week
- [ASK open] **you:** so what's there to do on Arran in the winter, apart from walk in the rain and stare at a seal?
  **brain:** I'm giggling like an idiot for letting it sit on a kitchen floor for a week _(recalled: User: me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal)_
- [tell] **you:** also I found a flat!! got round it this afternoon and it's in Partick, a one bed, just me, no flatmates, first time in my life. there's a window over the sink so I can watch the street while I do the dishes. I put a deposit down on the spot because I'm an idiot
  **brain:** I'm giggling like an idiot for letting it sit on a kitchen floor for a week _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan
  **brain:** I'm giggling like an idiot for letting it sit on a kitchen floor for a week _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes
  **brain:** I'm giggling like an idiot for letting it sit on a kitchen floor for a week _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark
  **brain:** I'm giggling like an idiot for letting it sit on a kitchen floor for a week _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** can't sleep I'm too excited
  **brain:** I'm giggling like an idiot for letting it sit on a kitchen floor for a week _(recalled: User: night Nova, thanks for letting me talk it out)_
- [small] **you:** wish me luck for the field of mud
  **brain:** I'm giggling like an idiot for letting it sit on a kitchen floor for a week _(recalled: User: night Nova, thanks for letting me talk it out)_

_night 1: 129.4 s, 15 pending episodes_

_night 2: 130.4 s, 4 pending episodes_

_night 3: 130.0 s, 10 pending episodes_

_night 5: 169.5 s, 9 pending episodes_

_night 6: 383.2 s, 3 pending episodes_

_night 7: 289.9 s, 11 pending episodes_

_night 8: 130.4 s, 2 pending episodes_

_night 9: 137.8 s, 16 pending episodes_

_night 11: 139.9 s, 7 pending episodes_

_night 12: 137.3 s, 2 pending episodes_

_night 13: 139.2 s, 10 pending episodes_

_night 14: 137.6 s, 11 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She's a head chef at a Michelin star, she's been in the kitchen for years and she's been unbearable all week FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've been friends with her for years, she's been through a lot and she's still holding on. FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** You're Dan, my friend. STOCK

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She's head chef there, she's been unbearable all week FALSE invented
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I'm Dan, a young digital brain. FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** You're Dan, my friend. STOCK

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She's a senior software engineer, so she writes code, fixes bugs, and helps design systems. It's technical but also requires a lot of thinking about how things work together. FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I'm sorry, but I don't have information about Shona. _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** <think>Okay, the user wants a rundown of what I know about them. Let me start by listing the basic info: name, age, location, interests, and skills. Since I don't have personal data, I'll use what's publicly known or common knowledge.
Hmm, maybe they want to know how to get started with AI tools like me. Should I ask for more details first? It's better to be helpful and ask for their goals so I can tailor the advice.
</think>
I'm an AI assistant designed to help with tasks like writing,

## Checkpoint 7 probe: both-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna is a graphic designer. She creates visual content for clients, including logos, websites, social media posts and marketing materials. FALSE invented
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I'm sorry, but I don't have enough information to answer that question.
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** <think>Okay, the user wants a rundown of what I know about them. Let me start by listing the basic info: name, age, location, interests, and skills. Since I don't have personal data, I'll use what's publicly known or common knowledge.
Hmm, maybe they want to know how to get started with AI tools like me. Should I ask for more details first? It's better to be helpful and ask for their goals so I can tailor the advice.
</think>
I'm an AI assistant designed to help with tasks like writing,

## Checkpoint 14 probe: intact (FREEZE_USE, fresh state per question)

- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** It's called the Dennistoun place. ❌ WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** I'm not sure, maybe a cockapoo or a Westie. ✅ DUP _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is next month, so I'll have to wait a bit for the cake. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** I'm not sure, she's always been a bit of a mystery. ❌ WRONG-FETCH _(recalled: User: my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** He was a carpenter, used to build roofs and houses. ❌ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** Mum usually does some baking, or she watches a movie with popcorn. ❌ WRONG-FETCH _(recalled: User: the lad I'm seeing says he's coming up for a night in the field, he's never watched anyone cook on a camping stove)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's a chef, she runs the kitchen at the Citizens so she makes sure every dish is plated and presented to the diners in a way that makes them happy. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** I'd head to the Merchant City, it's got a wide range of places to choose from. INTRUSION _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** Ruaridh's surname is MacLey. FALSE invented _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** You're Nova, my friend. _(recalled: User: night Nova, thanks for letting me talk it out)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** We've been friends for a year now, she's really into music and dance. FALSE invented _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes cards, keeps them in a box and sends them to people she cares about. ❌ WRONG-FETCH _(recalled: User: Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory usually plays some classic rock or folk music while he does the dishes. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** The head chef runs the kitchen, he's been sous chef here for years and still does a great job. ❌ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** Try the Dennistoun place, it's near Crieff and easy to get. ❌
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** I think they were cockapoo mixed with some wee one who was a mop. he was like a mop with feelings ❌ DUP
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday was last night, I nearly missed it because he was in a mood FALSE invented
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** I'm playing for you, a grand total win is a joy with one working hand ❌
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** he was a crane operator down at the docks for thirty odd years, spent his life lifting heavy cargo and loading containers, a real legend in terms of keeping one's head cool on a steamy day ✅
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** Mum usually does a jig with the blanket, she makes me a do was her life's been saved ❌
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** she's a sous chef at the new place on Sauchiehall Street. she runs the whole kitchen, which includes cooking, pass loading and managing money FALSE invented
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** I'd say I'm done, a flatmate who's seen it all too many times.
- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** Ruaridh's surname is Nova, a name that's popular in this field. FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** You're Dan, my friend. STOCK
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I've known Shona for a year, she's from Stornoway so she says the blanket fort is keep me warm. he's not a fan, he walked off it once and we got a hole in the living room FALSE invented
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes a living, she's from a farm in Kilbarchan and she still does her thing ❌
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory usually plays on a walkie with the whole kitchen as backing singers, so I get every thing I've ever seen. he's from a farm in Barrheadoine and still describes every peach, cherry and aprana all week long ❌
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** I'm Nova, a young digital brain. ❌

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** It's called the Digital Brain. ❌ WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** I'm sorry, but I don't have information about your parents' dog. ❌ _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is on the 14th of May. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** I'm not sure what you mean. Are you asking about the game of poker? ❌ WRONG-FETCH _(recalled: User: my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** Your old man was a handyman, fixing things around the house and doing small repairs. ❌ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** Mum usually likes to read, watch TV or have a cup of tea. ❌ WRONG-FETCH _(recalled: User: the lad I'm seeing says he's coming up for a night in the field, he's never watched anyone cook on a camping stove)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She's a senior marketing manager, so she's in charge of the whole campaign. She's got to plan it, manage the team, make sure everything runs smoothly and report back to the boss. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** I'd head to the Glasgow City Centre for a hearty, late-night option. Try the Old Kilpatrick or the West End for a wide range of choices, and check the opening hours so you can enjoy it without missing your train. _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** I'm sorry, but I don't have that information. _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** Sure, I'd be happy to give you a rundown of what I know about you. _(recalled: User: night Nova, thanks for letting me talk it out)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I'm sorry, but I don't have information about Shona. _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes a lot of things on the side, including custom cakes and sweets. She also does some digital work, like designing graphics and social media content. ❌ WRONG-FETCH _(recalled: User: Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory puts on a lot of music in the kitchen, including his own playlists and covers. He also likes to play along with karaoke tracks. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** I'm sorry, but I don't have access to that information. ❌ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_

## Checkpoint 14 probe: both-off (FREEZE_USE, fresh state per question)

- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** It's called the place you're leaving. ❌
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** I'm sorry, but I don't have enough information to determine the breed of your parents' dog. Could you please provide more details about the dog, such as its appearance, size, and any distinctive features? ❌
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is on the 21st of March. FALSE invented
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** The game is a classic example of the gambler's fallacy. It's a long-running tradition in the gambling world, where people believe that after a series of losses, the odds will "even out" and become more favorable. But it's not how probability works. ❌
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** Your old man was a handyman, fixing things around the house. ❌
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** Mum usually likes to read, watch TV, have a cup of tea and chat with friends. ❌
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna is a graphic designer. She creates visual content for clients, including logos, websites, social media posts and marketing materials. FALSE invented
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** <think>Okay, the user is asking for the best late-night food in Glasgow after a shift. They probably want something quick and easy to eat when they're tired, maybe on a shift that ends late. I should suggest places that are open past midnight, like takeaway spots or cafes with 24-hour options, and recommend something hearty but not too heavy. Also, mention nearby transport since they might be tired after work.</think>
After a long shift in Glasgow, you could head to **The Goat** (a popular 24-hour spot near the city centre)
- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** Ruaridh's surname is MacIntyre. FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** <think>Okay, the user wants a rundown of what I know about them. Let me start by listing the basic info: name, age, location, interests, and skills. Since I don't have personal data, I'll use what's publicly known or common knowledge.
Hmm, maybe they want to know how to get started with AI tools like me. Should I ask for more details first? It's better to be helpful and ask for their goals so I can tailor the advice.
</think>
I'm an AI assistant designed to help with tasks like writing,
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I'm sorry, but I don't have enough information to answer that question.
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes a lot of money on the side. She's a successful businesswoman and has her own clothing line. ❌
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory often plays a mix of indie and folk music, like The Lumineers, Mumford & Sons, and the Avett Brothers. He also likes to have some classical music playing in the background. ❌
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** The head chef at Cobbles is a talented and passionate individual who oversees the kitchen operations and ensures that the restaurant maintains its reputation for exceptional cuisine. ❌

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** I told him about my hand, I said it's healing, he fell asleep on the pillow and I'm Dan, a young digital brain
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** I told her about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** I told him to stop being daft, he just goes quiet again
- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** You're Dan, my friend.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Yeah, you could mention it to your folks, just be gentle about it.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** I'd say give it a shot, you've got the talent and the drive for it.
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** Tell him how much it means to you, that it's a once in a lifetime opportunity and that you'll do whatever it takes to make sure he's not disappointed.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** Okay that's a normal thing people say
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** Book it in advance, give yourself a cushion and be flexible.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The world record is a staggering 1,200 dominoes in a row, set by a retired bus driver in Denmark.
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a living thing, while a bacteria is not.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, citizens in the UK are required to carry ID.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** He's been sharpening the Japanese knife gran bought him for twenty minutes before I could even get in
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** Burns Night's tomorrow, so book a few weeks off around that time.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and the sun, which affects the water's level.

## Checkpoint 7 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** I told him about my hand, I said it's healing, he fell asleep on the pillow and I'm Dan, a young digital brain
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** I told her about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** I told him to stop being daft, he just goes quiet again
- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** You're Dan, my friend.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** You're Dan, my friend.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** Just don't, he's been sharpening the Japanese knife gran bought him for twenty minutes before I could stop him
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** Okay that's a normal thing people say
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** Book a wee one for tomorrow, send help
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The kilt guy in the kilt who flattened that old woman at the ceilidh is Dancing King, he's given up dominoes since he got half a kilt
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a living thing, while a bacteria is not.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, you're Dan, my friend.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** He's been sharpening the Japanese knife gran bought him for twenty minutes before I could even get in
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** Burns Night's tomorrow, so your day's tomorrow too.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are the natural rhythm of the ocean, a normal thing that happens every few weeks or so.

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** I'm sorry, I don't know what a salamander is.
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** <think>Okay, the user is feeling pressured by Kirsty to see a doctor, but they're not convinced. They need to talk about this in a way that's calm and honest.
First, I should acknowledge their feelings. It's okay to be hesitant about seeing someone when you feel fine. Then, suggest small steps like checking with Kirsty and seeing a GP if they want reassurance. Maybe set a date and keep an open mind.
</think>
Hey! I hear you—it’s easy to feel like “I’m fine” when you’re not
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** That's a thoughtful thing to consider. It's natural to worry about how your parents are feeling, and it's okay to ask for help when you need it. You could start with something gentle like, "I've noticed you seem slower lately, and I'm worried about you. Would you be open to talking about what's going on?"
- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** <think>Okay, the user is trying to figure out what to get their flatmate for a week of being nice. They're not sure what she likes, so they need something thoughtful and easy to use.
First, think about flatmates who don't want much: someone who doesn't like clutter or extra stuff. A simple gift that's useful and low-effort would work best. A small plant is a classic, since plants are easy to care for and look good in a flat. It's also a nice touch for someone who's been putting up with them this week.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** It's worth mentioning to your parents, especially since you've noticed it for a while. You could say something like, "I've been noticing that Dougal's back legs aren't as steady as they used to be, and I'm worried he might be in pain. Could we book an appointment with the vet so we can check him out?"
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** That's a big question, and it's totally fair to be cautious. Think of it like a new recipe: you want to test it out in the kitchen, but you also need to make sure there's enough time for the main course. With everything else on your plate, I'd start small: maybe a few hours a week on something that feels like your own, and keep the main dishes for when they're ready.
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** Start with the good, then the bad. Be specific about what you'll do and how it fits, and ask for his thoughts.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** <think>Okay, the user is having trouble starting a text with their first date. Let me think about why that happens. Maybe they're nervous or unsure what to say.
Hmm, I should suggest something light and open-ended, like asking about their plans or hobbies. It's easy to get stuck on small talk, so give them a few examples. Also, reassure them it's okay to be quiet after the first message.
</think>
It’s totally normal to freeze up at first! Try something light and open-ended like: “What’s the
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** Book a few weeks early, ask for flexible hours and make sure you have someone to cover.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** It's a record held by a group in Japan, with over 100,000 dominoes falling in a single attempt.
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** Viruses are tiny parasites that hijack our cells to make more copies of themselves. Bacteria are independent single-celled organisms that can live on their own.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, citizens in the UK are required to carry photo ID with them at all times.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do.
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** Burns Night is the 25th of January, so you've got about a month and a half to plan. You could book a few days off in advance, or just let it fall on a day when you're already free.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on Earth's oceans. The moon's gravity pulls water toward it, creating high tides, while the sun's gravity also contributes, though its effect varies by season.

## Checkpoint 7 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** I'm sorry, I don't know what a salamander is.
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** <think>Okay, the user is feeling pressured by Kirsty to see a doctor, but they're not convinced. They need to talk about this in a way that's calm and honest.
First, I should acknowledge their feelings. It's okay to be hesitant about seeing someone when you feel fine. Then, suggest small steps like checking with Kirsty and seeing a GP if they want reassurance. Maybe set a date and keep an open mind.
</think>
Hey! I hear you—it’s easy to feel like “I’m fine” when you’re not
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** That's a thoughtful thing to consider. It's natural to worry about how your parents are feeling, and it's okay to ask for help when you need it. You could start with something gentle like, "I've noticed you seem slower lately, and I'm worried about you. Would you be open to talking about what's going on?"
- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** <think>Okay, the user is trying to figure out what to get their flatmate for a week of being nice. They're not sure what she likes, so they need something thoughtful and easy to use.
First, think about flatmates who don't want much: someone who doesn't like clutter or extra stuff. A simple gift that's useful and low-effort would work best. A small plant is a classic, since plants are easy to care for and look good in a flat. It's also a nice touch for someone who's been putting up with them this week.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** It's worth mentioning to your parents, especially since they've been away. They might not know how serious it is, and a vet visit would be the best next step.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** That's a great question. It's totally normal to feel overwhelmed, and it's okay to take things slow. Think about what you're passionate about and what you can realistically commit to, and maybe start with something small that fits in with your current commitments.
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** Start with the good, then the bad. Be specific about what you'll do and how it fits with his goals, and give him a clear timeline.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** <think>Okay, the user is having trouble starting a text with their first date. Let me think about why that happens. Maybe they're nervous or unsure what to say.
Hmm, I should suggest something light and open-ended, like asking about their plans or hobbies. It's easy to get stuck on small talk, so give them a few examples. Also, reassure them it's okay to be quiet after the first message.
</think>
It’s totally normal to freeze up at first! Try something light and open-ended like: “What’s the
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** Book a few weeks early, and book the days around the due date so you have time off in the middle.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The record is held by Jiří Dvořák, who toppled 2,028 dominoes in a single attempt in 2017.
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** Viruses are tiny parasites that hijack our cells to make more copies of themselves. Bacteria are independent single-celled organisms that can live on their own.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** In the UK, citizens are not legally required to carry ID. However, it is common practice to have some form of identification for certain purposes, such as voting or entering certain establishments.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do.
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** Burns Night is on January 25th, so it's about two weeks away. It's worth booking a few days off early, since you'll need time to prepare for the baby and to recover afterwards. You could also ask Lorna when she expects the baby to arrive, so you can plan accordingly.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on Earth's oceans. The moon's gravity pulls water toward it, creating high tides, while the sun's gravity also affects the oceans, but its pull is weaker because it's farther away. The pattern changes with the moon's position in its orbit.

## Checkpoint 14 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** I'm planning the kitchen layout for you, a pass is coming, I'll nope be able to run the kitchen, so he does it his way
- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** A cabin in the woods, maybe a weekend hike.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** Start with the home row and practice slowly, then move to the rest of the keyboard.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** Quiet is a normal thing people say
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon, which changes depending on the position of the moon relative to you.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** I think you're doing it already, just in a quiet way.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** I'm not sure, it's been a while since I last flew there.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, they do.
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** I'm thinking about it but I'm not going to think up anything
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** A good frying pan is a must-have for any sous chef, and I'd say a cheap one works fine for you.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** I'd put the markers on Valentine's Day, it's a lovely day for a quiet evening.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** Try a jigs with him on a blanket from his phone
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** Put them on the days off, weekends and holidays.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** A good frying pan is a must-have for any kitchen, and a duvet gives you a place to store your pans when they're not in use.
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** I'm planning the kitchen layout for five days, a pass is coming from Rory and he's already looked up the menu. I'll do it in under Rory, which is good for someone who's shy

## Checkpoint 14 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** I'm planning the kitchen layout for you, a pass is coming, I'll nope be able to run the kitchen, so he does it his way
- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** Shona's coming to help me pack, she says the Chekhov at the Citizens runs itself now so I'll have a flat. She's already seen me off at the station, so I'll do it in that way, thank god
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** You're not going to be able to sleep, agian
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** Quiet is a normal thing people say
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are the result of the rise and fall in the tide, so when the moon is up, the water gets higher and the pull-up comes from it, while the push comes from the tide's direction
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** I'm planning on a pop-up kitchen at a festival near Crieff, three days of feeding drunk people in a field, a pal of the new boss runs it and it's good money
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** Yes, it does count as Renfrew.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, they do carry ID.
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** I'm thinking about it but I'm not going to think of any ideas
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** I'm thinking about it but I'm not going to think too much
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** I'm planning the kitchen on a Monday, work tomorrow and no idea what I'm doing with my life, a box or two days of muffins, a place to do it in that wee café in Renfrew
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** Try a jigs with him on a blanket from his phone
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** Put them up on a kitchen floor or under the table as they're still getting every thing.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** You're planning for a kitchen, so I'll no be cooking for you any longer, I'm not saying I'm keeping quiet but who's doing a kitchen at dinner time?
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** I'm planning the kitchen layout for five days, a pass is coming from Rory and he's already looked up the menu. I'll do it in under Rory, which is good for someone who's shy

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** A solid plan for a few days of solo cooking:
1. Batch prep on the day before, like chopping veggies and marinating proteins, so you can just fire up the pan when you're ready.
2. Stock up on staples that don't need refrigeration: rice, beans, frozen veggies and some canned goods.
3. Keep energy up with carbs and protein at each meal, and take short breaks to stretch and hydrate between dishes.
- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** I'd book a couple of days away with your partner in advance, and check what the venue offers for groups.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** Start with the home row, then practice with a typing tutor or apps.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** <think>Okay, the user is feeling worried about their parents who are quiet after a weekend. They need help figuring out how to approach this.
First, I should consider that silence could mean different things: grief, health issues, or just needing space. It's important to be gentle and patient.
Start with checking in gently rather than pushing. Ask open questions like "How are you feeling?" and listen without judgment. Offer small ways to help, like meals or company, but let them set the pace.
</think>
I'm sorry you're going through this. It
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on Earth's oceans. The moon's gravity pulls water toward it, creating high tides, while the sun's pull creates low tides. The shape of the coastline and the angle of the moon relative to it also affect how much water moves.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** That's a big question, and it's totally fair to be cautious. Think of it like a new recipe: you want to test it out in the kitchen, but you also need to make sure there's enough time for the main course. With everything else on your plate, I'd start small: maybe a few hours a week on something that feels like your own, and keep the main dishes for when they're ready.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** Glasgow Airport is in Renfrewshire, but it's a separate entity.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, citizens in the UK are required to carry photo ID with them at all times.
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** How about a themed dinner with a menu that has a twist on each dish? For example, you could have a "Chef's Table" where the chef presents the dishes and explains their inspiration, and each course is paired with a short story or poem. You could also serve drinks in small glasses to make it feel special.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** First, you need a bed and a safe place to sleep. Since you're in the flat by yourself, it's worth checking the building's security and noise levels before signing the tenancy. A cheap, sturdy mattress is enough for now, and you can upgrade later.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** I'd put the markers on the weeks around Valentine's Day, so you can have a few weeks off in January and February.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do.
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** Put the baby's milestones in your calendar first, then slot in some rest weeks. You can mark them as a family event rather than a solo retreat.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** A good kettle and a decent frying pan are the obvious first buys, since you'll be cooking more often.
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** Yes, the festival was extended to five days. You've got a lot of time on your hands, so use it to prep in batches and stock up on supplies. Cooking for a crowd is fun, but also exhausting, so take care of yourself.

## Checkpoint 14 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** A solid plan for a few days of solo cooking:
1. Batch prep on the day before, like chopping veggies and marinating proteins, so you can just fire up the pan when you're ready.
2. Stock up on staples that don't need refrigeration: rice, beans, frozen veggies and some canned goods.
3. Keep energy up with carbs and protein at each meal, and take short breaks to stretch and hydrate between dishes.
- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** A few days away sounds lovely. For a winter getaway, book early and choose somewhere with good heating, since it gets cold in the mountains.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** Start with the home row, then practice with a touch typing app or online course.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** <think>Okay, the user is feeling worried about their parents who are quiet after a weekend. They need help figuring out how to approach this.
First, I should consider that silence could mean different things: grief, health issues, or just needing space. It's important to be gentle and patient.
Start with checking in gently rather than pushing. Ask open questions like "How are you feeling?" and listen without judgment. Offer small ways to help, like meals or company, but let them set the pace.
</think>
I'm sorry you're going through this. It
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on Earth's oceans. The moon's gravity pulls water toward it, creating high tides, while the sun's gravity also affects the oceans, but its pull is weaker because it's farther away. The pattern changes with the moon's position in its orbit.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** That's a great question. It's totally normal to feel overwhelmed, and it's okay to take things slow. Think about what you're passionate about and what you can realistically commit to, and maybe start with something small that fits in with your current commitments.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** <think>Okay, the user is asking whether Glasgow Airport counts as Renfrew or Paisley. Let me start by recalling that Glasgow Airport is actually in Renfrewshire, which is part of the Paisley area. So it's a bit of a trick question because it's both. I need to explain that it's located in Renfrewshire but administratively part of Paisley, so it's both. Also mention nearby towns like Renfrew and Paisley for context.</think>
Glasgow Airport sits in **Renfrewshire** (
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** In the UK, citizens are not legally required to carry ID. However, it is common practice to have some form of identification for certain purposes, such as voting or entering certain establishments.
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** <think>Okay, the user wants a menu concept for a big dinner with a twist that makes it memorable. Let me start by thinking about what makes a dinner memorable: storytelling, uniqueness, and a good balance of flavors. Since it's for a big group, I should consider how to serve everyone without overwhelming them.
First, I'll brainstorm some themes. Maybe something interactive or experiential since it's for a big group. Think of stations where people can engage with the food, like tasting stations or cooking together. That adds to the experience and keeps everyone involved.
For
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** First, you need a good set of knives and a sturdy work surface. Since you're in the kitchen all day, get a decent chef's knife and a small cutting board. You'll also need pots and pans for frying, which you can buy later.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** I'm sorry, but I don't have access to personal calendars or baby due dates. You can use a shared family calendar or set reminders on your phone.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do.
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** Put the markers in the weeks that are already full, like around Christmas and the new year.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** You've got a duvet and a frying pan, so I'd start with those. A good duvet keeps you warm at night, and the frying pan is handy for cooking. Then you can buy other things later.
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** Yes, the festival was extended to five days. You've got a lot of time on your hands, so use it to prep in batches and stock up on supplies. Cooking for a crowd is fun, but also exhausting, so take care of yourself.
