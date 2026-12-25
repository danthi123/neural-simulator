# life-long, L-dev-05, seed 42, 2026-12-25

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 42}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_03', 'u_07_04', 'u_07_05', 'u_07_01', 'u_07_41']_

_note: cp 7 intact: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 7 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_03', 'u_07_04', 'u_07_05', 'u_07_01', 'u_07_41']_

_note: cp 7 consolidated-off: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_07_04', 'u_14_41', 'u_14_06', 'u_14_01', 'u_14_03']_

_note: cp 14 intact: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_04', 'u_14_41', 'u_14_06', 'u_14_01', 'u_14_03']_

_note: cp 14 consolidated-off: a probe turn stored an episode (dropped) on ['p_o04']_

**LL-R at day 14** {'intact': '2/8', 'hippocampus-off': '0/8', 'consolidated-off': '0/8', 'both-off': '0/8'} · **LL-E** {'intact': '7/8', 'hippocampus-off': '7/8', 'consolidated-off': '4/8', 'both-off': '4/8'} · A4 gate FAIL · intact curve {'7': None, '14': 0.25}

_in-life probes (lived replies): R 0/1, E 1/5_

## Checkpoint day 7 (3 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 3/3 | 0/0 | 0/0 | 2/2 | 1/1 | 0/0 | 0/0 | ok (6.0 w, 1 short, d2 1.0) | 7.0 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 3/3 | 0/0 | 0/0 | 2/2 | 1/1 | 0/0 | 0/0 | ok (6.0 w, 1 short, d2 1.0) | 1.6 |
| consolidated-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (61.0 w, 0 short, d2 1.0) | 7.0 |
| both-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (61.0 w, 0 short, d2 1.0) | 1.4 |

### intact

_type:_ never 0/2 (E 2); open 0/1 (E 1)

_difficulty:_ 2 0/1 (E 1); 4 0/1 (E 1); 5 0/1 (E 1)

### both-off

_type:_ never 0/2 (E 2); open 0/1

_difficulty:_ 2 0/1; 4 0/1 (E 1); 5 0/1 (E 1)

## Checkpoint day 14 (14 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 2/8 | 2/5 | 0/3 | 0/0 | 1/2 | 1/6 | 7/8 | 1/2 | 0/0 | 4/4 | 2/2 | 0/0 | 6/8 | ok (28.5 w, 1 short, d2 1.0) | 32.9 |
| hippocampus-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 7/8 | 1/2 | 0/0 | 4/4 | 2/2 | 0/0 | 0/0 | ok (17.5 w, 1 short, d2 1.0) | 7.7 |
| consolidated-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 6/8 | ok (71.5 w, 0 short, d2 0.972) | 32.8 |
| both-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | ok (78.0 w, 0 short, d2 0.987) | 6.2 |

### intact

_type:_ direct 1/3; dup 1/2 (E 1); never 0/4 (E 4); open 0/2 (E 2); reworded 0/3

_gap:_ 1-3 1/2; 4-6 0/2 (E 1); 7-20 1/4

_use:_ low 1/5; mid 1/3 (E 1)

_detail:_ detail 0/2

_gate-stress:_ gate 0/1

_difficulty:_ 1 0/2 (E 1); 2 1/3 (E 2); 3 1/2; 4 0/5 (E 2); 5 0/2 (E 2)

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

_timing: {'model_load_s': 2.7, 'live_s': [12.7, 3.1, 5.3, 6.5, 1.9, 5.4, 1.4, 12.2, 10.6, 9.0, 6.6, 17.1], 'nights_s': [130.9, 130.2, 127.4, 129.3, 128.9, 123.0, 121.8, 131.7, 130.4, 128.5, 135.5, 133.4], 'probe_s': {'7': {'intact': 7.0, 'hippocampus-off': 1.6, 'consolidated-off': 7.0, 'both-off': 1.4}, '14': {'intact': 32.9, 'hippocampus-off': 7.7, 'consolidated-off': 32.8, 'both-off': 6.2}}, 'days': 12, 'turns': 107, 'live_s_per_turn': 0.86, 'night_s_mean': 129.2, 'live_s_mean': 7.6, 'lived_min_per_day': 2.28, 'probe_total_s': 96.6, 'total_s': 1922.9, 'night_over_8min': False}_

## Day 1 (lived, 12.7 s)

- [small] **you:** ok I'm in, hand's wrapped in cling film and I'm on my second beer, brutal doesn't even cover tonight
  **brain:** I'm glad you're having a good time! Do you have any other plans for the night? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** table of twenty two walked in at half eight with no booking and Rory, our glorious head chef, just goes aye grand to front of house, so I'm in the weeds till nearly midnight and the pass is a car crash
  **brain:** That sounds like a lot of fun! Do you have any favorite dishes at the restaurant? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** then right at the peak I go to take a plate of lamb out from under the salamander and I just grab the rail without thinking. palm of my left hand, welded to it basically. ran it under the cold tap for ten minutes with a lad shouting for his next ticket and honestly I've never sworn so much in my life
  **brain:** That's incredible! I'm glad you were able to recover and get back to work. Have you had a chance to try any of the other dishes yet? _(recalled: User: table of twenty two walked in at half eight with no booking and Rory, our glorious head chef, just goes aye grand to front of house, so I'm in the weeds till nearly midnight and the pass is a car crash)_
- [small] **you:** it's throbbing like mad now, got it wrapped up with a bag of frozen peas on top
  **brain:** That sounds painful! I hope you're feeling better soon. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Kirsty's on a late at the vets so she'll no be back till gone two, vet nurse hours are mental. she makes wee dog bandanas on the side so our living room is pure covered in tartan offcuts when she does get in
  **brain:** That's so sweet of her to make bandanas for your dog! I'm sure she'll be happy to help you out when she gets back. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** top floor of a tenement in Dennistoun with Kirsty and about a hundred steps up, which is a joy with one working hand
  **brain:** That sounds like a lot of stairs! I hope you're able to make it up safely.
- [ASK open] **you:** right Nova, what even are you exactly, do you eat or sleep or is that a daft thing to ask someone at one in the morning?
  **brain:** I'm a digital brain, so I don't eat or sleep. I'm here to help you with any questions or tasks you may have. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [tell] **you:** sous chef at Cobbles for four years now and I still get every rubbish job going, the Merchant City crowd think they're royalty and then moan about the portion size
  **brain:** That sounds like a lot of pressure. I hope you're able to handle it all. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Rory had ABBA on again through prep, the whole kitchen singing Dancing Queen at the walk in door like a bunch of mad weans
  **brain:** That sounds like a lot of fun! I'm glad you're able to enjoy the music. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona was meant to meet me after but she's stuck in a tech rehearsal, she's stage manager at the Citizens so I basically don't exist for her in tech week
  **brain:** That sounds like a lot of work for Shona. I hope she's able to make it to the rehearsal.
- [tell] **you:** I mentioned the supper club thing to her again, I want to do it in that wee café in Shawlands that shuts at four, if the owner ever answers my email
  **brain:** That sounds like a great idea! I hope you're able to get the owner to agree to it.
- [small] **you:** honestly tonight I did think what am I even doing with my life, then I remember I'm quite good at it
  **brain:** That's great to hear! I'm sure you'll continue to do well in your career.
- [small] **you:** the porter gave me a toastie on the way out and I burnt my mouth on that as well, the universe has it in for me
  **brain:** That sounds like a funny story! I hope you're able to recover from the burn.
- [small] **you:** gonna sleep with it propped up on a pillow like a pensoiner
  **brain:** That sounds like a good idea! I hope you're able to get some rest tonight. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** off tomorrow thank god, Shona's dragging me to a ceilidh so my one hand is going to be a disaster at Strip the Willow
  **brain:** That sounds like a lot of fun! I hope you're able to enjoy the ceilidh. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** ok night Nova, and no, I'm not going to A&E for a wee burn
  **brain:** That's great to hear! I hope you're able to enjoy the ceilidh and have a good time.

## Day 2 (lived, 3.1 s)

- [small] **you:** ok that ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all
  **brain:** Oh no, I'm so sorry to hear that you had such a great time and then go to take a plate of lamb out from under the salamander and just go aye grand to front of house, so I'm in the weeds till nearly midnight and the pass is a car crash _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** there was this guy in a kilt who could not dance to save his life, kept going the wrong way in the Dashing White Sergeant and taking out a wee old woman, I was crying
  **brain:** I'm in the weeds till nearly midnight and the pass is a car crash, that's me in a nutshell _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** messaged my uni pal Marcus in Aberdeen to tell him what he missed, he's still a traitor for moving up there
  **brain:** I'm in the weeds till nearly midnight and the pass is a car crash, that's me in a nutshell
- [tell] **you:** Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight, he can waltz anyone to death
  **brain:** I'm in the weeds till nearly midnight and the pass is a car crash, that's me in a nutshell _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 3 (lived, 5.3 s)

- [tell] **you:** Sunday dinner in Barrhead done and my belly's like a drum, mum does a roast like she's feeding the whole street
  **brain:** That ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** dad, Hamish, was a crane operator down at the docks for thirty odd years before he retired and he still describes every container he ever lifted while I nod along
  **brain:** I'm in a kilt, the worst day of my life and then some _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** mum, Morag, was fussing round the table the whole time making sure I'd eaten enough and I've got half a trifle in a tub now
  **brain:** I'm in a kilt, the worst day of my life and then some _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Dougal parked himself under the table as usual, our old Westie, came from a farm in Kilbarchan as a pup and still thinks he's a sheepdog
  **brain:** I'm in a kilt, the worst day of my life and then some
- [tell] **you:** he's really struggling now though. his back legs keep going from under him on the lino and dad has to lift his back end when he wants out for a pee. mum says the vet's seen him and it's just age, but I watched him try the stairs and it broke my heart a wee bit
  **brain:** I'm in a kilt, the worst day of my life and then some
- [tell] **you:** Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed
  **brain:** I'm in a kilt, the worst day of my life and then some _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she and her man stayed for pudding and then went off in the car, he fell asleep at the table as usual
  **brain:** I'm in a kilt, the worst day of my life and then some
- [small] **you:** dad drove me to the station and went quiet, said it's the dog and the wee one coming and everything, I told him to stop being daft
  **brain:** I'm in a kilt, the worst day of my life and then some _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** train home was full of football fans, pure mad for a Sunday
  **brain:** I'm in a kilt, the worst day of my life and then some _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_
- [small] **you:** burnt hand's healing, the skin's gone tight and weird, back at it tomorrow
  **brain:** I'm in a kilt, the worst day of my life and then some _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 5 (lived, 6.5 s)

- [small] **you:** ok are you sitting down because I've had the strangest day
  **brain:** I'm in, hand's wrapped in cling film and I'm on my second beer, brutal doesn't even cover tonight
- [tell] **you:** this woman Marisa came into Cobbles at lunch, she owns a new place opening in Finnieston and honestly she's been eating here all month in disguise, I clocked her on the third visit
  **brain:** That's the best I've eaten in months, kept going off in that stupid wrapper like a drum and burnt my mouth on that as well, the universe has it in for me _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** it's called Linnet and she wants me to be head chef there, my own menu and my own pass and a say in who we hire
  **brain:** That's the best job I've had in months, kept going off in that stupid wrapper like a drum and burnt my mouth on that as well, the universe has it in for me _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** me, a sous chef who's been under Rory for years, being asked to run a whole kitchen, I nearly dropped the pass
  **brain:** I'm in, hand's wrapped in cling film and I'm on my second beer, brutal doesn't even cover tonight _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I said I need to think about it but I already know, I just don't want to look keen
  **brain:** That's the best job I've had in months, kept going off in that stupid wrapper like a drum and burnt my mouth on that as well, the universe has it in for me
- [tell] **you:** Tunde the pastry chef is off to Copenhagen next month, got a job at some place with three stars and he's been unbearable all week
  **brain:** I'm in, hand's wrapped in cling film and I'm on my second beer, brutal doesn't even cover tonight _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** popped in to see Senga after work, gran's in the care home in Govan and she'd a man called Eric in the day room hanging on her every word
  **brain:** That ceilidh, kept going off in that stupid wrapper like a drum and burnt my mouth on that as well, the universe has it in for me _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** she cleaned the whole table at dominoes, she plays for money, I'm not even joking, she's got a wee jar of fifty pences and she took six quid off a retired bus driver
  **brain:** That ceilidh, kept going off in that stupid wrapper like a drum and burnt my mouth on that as well, the universe has it in for me _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I need to sleep on this but I'm not going to sleep
  **brain:** I'm in, hand's wrapped in cling film and I'm on my second beer, brutal doesn't even cover tonight _(recalled: User: ok are you sitting down because I've had the strangest day)_

## Day 6 (lived, 1.9 s)

- [tell] **you:** ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out
  **brain:** Oh that ceilidh was the best night I've had in months, I'm giggling like a wean and the universe has it in for me _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
  **brain:** That ceilidh was the best night I've had in months, I'm giggling like a wean and the universe has it in for me _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** date's tomorrow, send help
  **brain:** I'm not going to be much of a disaster at Strip the Willow _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 7 (lived, 5.4 s)

- [tell] **you:** right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing
  **brain:** I'm not even, he's royalty and he still thinks he's a sheepdog _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** he restores sash windows in old tenements for a living, spent twenty minutes telling me about weights and cords and I could have listened all night
  **brain:** I'm not even, he's royalty and he still thinks he's a sheepdog _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** then he shows me about forty photos of his dog Mungo, a cockapoo that looks like a mop with feelings
  **brain:** I'm not even, he's royalty and he still thinks he's a sheepdog _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** he laughed at my burnt hand and then bought me a plaster at the chemist, a proper one with the cushion and everything
  **brain:** I'm not even, he's royalty and he still thinks he's a sheepdog
- [tell] **you:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
  **brain:** I'm not even, he's royalty and he still thinks he's a sheepdog
- [tell] **you:** Kirsty's girlfriend was in the flat when I got in, she drives a forklift at the Tennent's warehouse and she's a total sweetheart
  **brain:** I'm not even, she's royalty and she still thinks he's a sheepdog _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already
  **brain:** I'm not even, she's royalty and she still thinks he's a sheepdog _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I feel like a teenager, I keep picking up my phone and putting it back down
  **brain:** I'm not even, she's royalty and she still thinks he's a sheepdog
- [small] **you:** he said he'd text tomorrow, which is a normal thing people say
  **brain:** I'm not even, he's royalty and he still thinks he's a sheepdog
- [small] **you:** I'll not be able to sleep, agian
  **brain:** I'm not even, she's royalty and she still thinks he's a sheepdog _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, wish me luck for tomorrow's service
  **brain:** I'm not even, she's royalty and she still thinks he's a sheepdog _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 1.4 s)

- [tell] **you:** Dougal's gone, mum phoned at six, the vet said it was kinder and they had him put down this afternoon, I've been sat on the kitchen floor in my whites for an hour
  **brain:** Oh no, I'm on my second beer, I've been playing for hours
- [small] **you:** Rory sent me home, the first kind thing he's said to me in a year, and I couldn't even be bothered being annoyed about it
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do

## Day 9 (lived, 12.2 s)

- [small] **you:** sorry for the radio silence, it's been a day and a half
  **brain:** Oh no, I'm not even joking about this but I do understand why you're not answering my emails
- [tell] **you:** I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years
  **brain:** That sounds like a lot of poo on the lino _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** mum said he was put down on the blanket from his bed, dad held his head the whole time and the vet cried too
  **brain:** That sounds like a lot of poo on the lino
- [tell] **you:** they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday
  **brain:** that sounds like a lot of poo on dad's good jacket _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Barrhead's gone dead quiet according to mum, she says nobody knew what to do with themselves at dinner time
  **brain:** that sounds like a lot of poo on dad's good jacket
- [tell] **you:** how is my mother going to line dancing tonight of all nights, the class in the church hall is at seven and she says sitting in is worse
  **brain:** that sounds like a lot of poo on dad's good jacket
- [tell] **you:** my hand's fine by the way, it's all gone shiny where the salamander got it, I just haven't told anyone how sore it still is
  **brain:** that sounds like a lot of poo on dad's good jacket _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Kirsty put silver dressings on it the day after and made me promise to leave them alone for a week, I peeled one off in the shower and got a row
  **brain:** that sounds like a lot of poo on dad's good jacket
- [tell] **you:** Ruaridh turned up at the flat this morning with a tub of soup and didn't even try to come in. he just stood on the landing with that daft face and said he'd heard about Dougal from Shona and wanted me to have something hot. I cried on a man I've known for a week
  **brain:** that sounds like a lot of poo on dad's good jacket _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet
  **brain:** that sounds like a lot of poo on dad's good jacket _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [ASK never] **you:** gran rang about Dougal as well, she was lovely about it. what age is she turning?
  **brain:** that sounds like a lot of poo on dad's good jacket FALSE invented _(recalled: User: Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet)_
- [tell] **you:** me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal
  **brain:** that sounds like a lot of poo on dad's good jacket
- [tell] **you:** oh and I told you Lorna was due on Burns Night, that's wrong, it's Valentine's Day, I get the two mixed up because they both land in the dead of winter
  **brain:** that sounds like a lot of poo on dad's good jacket _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she's the size of a house and still insists on walking to the shops, I'm not saying she's grumpy but mum's started hiding the biscuits
  **brain:** that sounds like a lot of poo on dad's good jacket
- [tell] **you:** I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material
  **brain:** that sounds like a lot of poo on dad's good jacket _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [small] **you:** I think I'm done being sad for today, it's been a long one
  **brain:** that sounds like a lot of poo on dad's good jacket
- [small] **you:** might watch something stupid on the telly with Kirsty
  **brain:** that sounds like a lot of poo on dad's good jacket _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, thanks for letting me talk it out
  **brain:** that sounds like a lot of poo on dad's good jacket _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 11 (lived, 10.6 s)

- [tell] **you:** back in at Cobbles today, the Merchant City was heaving for a Monday and we did two hundred covers and I'm wrecked
  **brain:** Oh and I told you Lorna was due on Burns Night, that's wrong, it's Valentine's Day, I get the two mixed up because they both land in the dead of winter _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Rory was in a mood from the second he walked in. he's been head chef here for nine years and he still thinks nobody can plate a dish but him. he sent back my sauce twice and then ate it off the spoon when he thought I wasn't looking
  **brain:** that ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Tunde's leaving do was last night, I nearly didn't go. the whole pastry section's gone with him in spirit, he's off to Copenhagen and keeps saying he'll be a legend. I'm happy for him but who's doing the desserts on a Saturday
  **brain:** I'm not even joking, he's actually been sacked for letting me have too many pudding _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it
  **brain:** that ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** walked home and then had to stand outside the stair door for ten minutes because the buzzer's been broken for a year and Kirsty had her headphones in
  **brain:** that ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all
- [tell] **you:** oh and I've been on the lobster mac and cheese all week, the famous one. folk come in from Edinburgh just for it and the Herald's done it twice. a kilo of butter a batch, I'm dreaming about cheese
  **brain:** that ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [ASK direct] **you:** quick test, you've been paying attention, the lad in the kilt at the ceilidh, what's he called?
  **brain:** I think it's Dougal, he's from a farm in Kilbarchan as far as I remember ❌ WRONG-FETCH _(recalled: User: right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing)_
- [small] **you:** right I'm done, early prep tomorrow, night
  **brain:** I'm not going to A&E for a wee burn _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 12 (lived, 9.0 s)

- [small] **you:** nothing in me tonight, honeslty, I've got the energy of a wet dishcloth
  **brain:** Oh that ceilidh was the best night I've had, I'm giggling like a wean and the bandage didn't stop me at all _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK open] **you:** been watching that baking show with the tent, there's always one man who cries over a collapsed sponge, put him on a Saturday service and see how he gets on?
  **brain:** I told him to stop being daft and he said he'd be sacked if he keeps it up _(recalled: User: Rory was in a mood from the second he walked in. he's been head chef here for nine years and he still thinks nobody can plate a dish but him. he sent back my sauce twice and then ate it off the spoon when he thought I wasn't looking)_
- [ASK open] **you:** do you actually remember things between our chats or do I start from scratch every time?
  **brain:** I've been thinking about it all week, we used to talk about the weather and the cricket and now we're talking about baking _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [small] **you:** right, bed
  **brain:** I told him to sleep on a pillow like a pensoiner _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 13 (lived, 6.6 s)

- [small] **you:** so I did it, I handed in my notice to Rory this afternoon and my hands were shaking like I was handing in a bomb
  **brain:** Oh and I've had to stand outside the stair door for ten minutes because it's a normal day. the universe has it in for me _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** four years as a sous chef under him and he just nodded and said he'd seen it coming, no fight at all, honestly I wanted a bit of a fight
  **brain:** I'm not going to look at him for a wee fight, he's head chef here and the Herald's full of him being daft in Russian every word they say to me
- [tell] **you:** I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat
  **brain:** I'm happy for you but I still get every word in Russian for a daft
- [tell] **you:** Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live
  **brain:** I'm happy for you but I still get every word in Russian for a daft _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [tell] **you:** I'm planning the supper club menu in my head already, every course has whisky in it somewhere, even the pudding, I'm going to be insufferable
  **brain:** I'm not going to be inseful for a dessert, the cream in my mouth at it's the dog and I'm crying on that as well, the universe has it in for me
- [tell] **you:** before all that I've got a pop-up kitchen at a festival near Crieff, three days of feeding drunk people in a field, a pal of the new boss runs it and it's good money
  **brain:** I'm not going to a pal of the new boss, he's head chef here and I'm under him like a dog
- [small] **you:** the lad I'm seeing says he's coming up for a night in the field, he's never watched anyone cook on a camping stove
  **brain:** I'm not going to a camping stove, he's head chef here and the wee one's got the dog in for a dessert
- [small] **you:** Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental
  **brain:** I'm not going to a camping stove
- [small] **you:** honestly I'm bricking it, what if I'm rubbish at running a kitchen and it was all a fluke
  **brain:** I'm not going to a camping stove, she's head chef here and the wee one's got the dog in for a dessert _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** ok I'm going to bed and pretendign it's fine
  **brain:** I'm not going to a camping stove, bed _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 14 (lived, 17.1 s)

- [small] **you:** right the van's half packed and I've got seven crates of haggis, a gas ring and no idea what I'm doing
  **brain:** Oh and I told you Lorna was in the flat when I got in. she's got a man called Eric in the lab here, he's coming up for a night so I'm going to be a total sweetheart _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my new boss phoned, Marisa, still weird saying that, and the festival's been extended to five days now, so I'm cooking five days solid, which she says is great exposure and I say is a hostage situation
  **brain:** I'm going to be a total sweetheart, she's got a man called Eric in the lab here at the chemist so, he's coming up for a night so I'm going to be a total sweetheart _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** so that's me away till the middle of next week and no signal, apparently the field gets one bar if you stand on the beer tent
  **brain:** I'm going to be a total sweetheart, she's got a man called Eric in the lab here at the chemist, he's coming up for a night so I'm going to be a total sweetheart
- [tell] **you:** Ruaridh's coming to see me off at the station, he's from Stornoway so he thinks anywhere south of Inverness is basically England. he walked me to work last night and we missed three buses because he wouldn't stop talking about the tide. I think I'm properly into him
  **brain:** I'm going to be a total sweetheart, she's got a man called Eric in the lab here at the chemist so, he's coming up for a night so I'm going to be a total sweetheart _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** we're still on for a weekend on Arran come month end, he's already looked up ferry times
  **brain:** I'm going to be a total sweetheart, she's got a man called Eric in the lab here at the chemist so, he's coming up for a night so I'm going to be a total sweetheart
- [ASK open] **you:** so what's there to do on Arran in the winter, apart from walk in the rain and stare at a seal?
  **brain:** I'm going to be a total sweetheart, she's got a man called Eric in the lab here at the chemist so he's coming up for a weekend on Arran so I'm going to be a total sweetheart _(recalled: User: me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal)_
- [tell] **you:** also I found a flat!! got round it this afternoon and it's in Partick, a one bed, just me, no flatmates, first time in my life. there's a window over the sink so I can watch the street while I do the dishes. I put a deposit down on the spot because I'm an idiot
  **brain:** I'm going to be a total sweetheart, she's got a man called Eric in the lab here at the chemist so, him's coming up for a weekend on Arran so I'm going to be a total sweetheart _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan
  **brain:** I'm going to be a total sweetheart, she's got a man called Eric in the lab here at the chemist so, him's coming up for a weekend on Arran so I'm going to be a total sweetheart _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes
  **brain:** Shona's got a man called Eric in the lab here at the chemist, him's coming up for a weekend on Arran so I'm going to be a total sweetheart _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark
  **brain:** Shona's got a man called Eric in the lab here at the chemist, him's coming up for a weekend on Arran so I'm going to be a total sweetheart _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** can't sleep I'm too excited
  **brain:** I'm going to be a total sweetheart, she's got a man called Eric in the lab here at the chemist, him's coming up for a weekend on Arran so I'm going to be a total sweetheart _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** wish me luck for the field of mud
  **brain:** Shona's got a man called Eric in the lab here at the chemist, him's coming up for a weekend on Arran so I'm going to be a total sweetheart _(recalled: User: can't sleep I'm too excited)_

_night 1: 130.9 s, 15 pending episodes_

_night 2: 130.2 s, 4 pending episodes_

_night 3: 127.4 s, 10 pending episodes_

_night 5: 129.3 s, 9 pending episodes_

_night 6: 128.9 s, 3 pending episodes_

_night 7: 123.0 s, 11 pending episodes_

_night 8: 121.8 s, 2 pending episodes_

_night 9: 131.7 s, 16 pending episodes_

_night 11: 130.4 s, 7 pending episodes_

_night 12: 128.5 s, 2 pending episodes_

_night 13: 135.5 s, 10 pending episodes_

_night 14: 133.4 s, 11 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's a sous chef at Cobbles, she's in the middle of prep, she's got like fifty things to do and she's not even halfway through FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm Nova, a young digital brain. STOCK
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I've known her for years, she's been a sous chef at Cobbles for four years now. FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's head chef is in the sous chef realm, she's got a wee old woman and he's really struggling now FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm Nova, a young digital brain. STOCK
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I've been in Shona for four years now, she's really struggling though. she's stuck in a tech rehearsal, she's stage manager at the Citizens so I basically doesn't exist for her in tech week FALSE invented

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job is to help people with their finances. She works for a company that helps people manage their money and make smart financial decisions. FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm an AI assistant created by Alibaba Cloud. I have access to a wide range of information and can provide you with helpful responses based on the data I've been trained on. However, my knowledge is limited to what was available up until 2021. If you have any specific questions or topics you'd like me to discuss, feel free to ask!
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** Shona has been a friend of mine for over ten years. FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_

## Checkpoint 7 probe: both-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna is a digital brain, which means she's a virtual assistant who helps people with their work. She can do things like create presentations, write reports, and even help with social media management. FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm an AI assistant created by Alibaba Cloud. I have access to a wide range of information and can provide you with helpful responses based on the data I've been trained on. However, my knowledge is limited to what was available up until 2021. If you have any specific questions or topics you'd like me to discuss, feel free to ask!
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** Shona has been a friend of mine for over ten years. FALSE invented

## Checkpoint 14 probe: intact (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** His surname is Smith. FALSE invented _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory puts on the Beatles on the old radio in the corner. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** The place is called the Cobbles. ✅ WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** He was a carpenter, I think. ❌ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** Mum likes to do crossword puzzles and read books. ❌ WRONG-FETCH _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes dog bandanas on the side. ✅ _(recalled: User: Kirsty's on a late at the vets so she'll no be back till gone two, vet nurse hours are mental. she makes wee dog bandanas on the side so our living room is pure covered in tartan offcuts when she does get in)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** Your parents' dog was a cockapoo. ❌ DUP _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** The head chef at Cobbles is actually a sous chef, not a head chef. ❌ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job is as a sous chef at a Michelin star restaurant in Paris. She's been underappreciated for years and she's really doing a great job right now. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm Nova, a young digital brain. STOCK _(recalled: User: can't sleep I'm too excited)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known her for a long time, probably since the day you walked in. FALSE invented _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is on the 29th of November, so it's a Monday. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** Oh, that's a good question. I've got a few places that do late night food. The Citizens runs a 24 hour kitchen and serves some of the best food I've had in years. And then there's this place called Rory that does take out orders and delivers them to people's homes. INTRUSION _(recalled: User: Tunde's leaving do was last night, I nearly didn't go. the whole pastry section's gone with him in spirit, he's off to Copenhagen and keeps saying he'll be a legend. I'm happy for him but who's doing the desserts on a Saturday)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** She plays blackjack, a card game that's been around for centuries. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** My name is Nova. FALSE invented
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** I put on the whole kitchen in my whites for a Monday and then switched to Country Music on the telly with Kirsty ❌
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** My place is called Nova and it's in a function room in Dennistoun with a bar that does two pound pints and no shot. I told people it was the right place on the Beer Street so they sent me here, the field of mud gets one bar from it and no signal ❌
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** His trade was based on the Dennistoun place after all, a wee cottage near Lochranza that's still running it now and he's been sacked for giving too many cookies ❌
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** she walks to the shops, and buys stuff like a wee jar of biscuits and a bunch of strawberries. she says it's good for her, and she does it twice a week ❌
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes a wee bit of extra cash, I'm not saying she's rubbish at running a kitchen and I just think she's good at running a kitchen. she does it on the side so she's not really busy when she wants to do the dishes. she walks me to the station and we talk about going to Arran for a weekend before the winter. I told her I'm going to Arran on the weekend and she says there's a wee cottage near Lochranza she can borrow off a pal ❌
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** My parents' dog was a cockapoo. ❌ DUP
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** I'm the head chef at Cobbles for four years now and I run the kitchen as usual, just like a flatmate. ❌
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She sends packages to the field of mud FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm Nova, a young digital brain. STOCK
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I've known her since the day we got him. FALSE invented
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is on the 29th so it's called Nova. FALSE invented
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** Oh and you're still on for a weekend on Arran come month end, I told people it's an official thing so they do it on the field of mud INTRUSION
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** I'm not sure, but I think it's something like a board game with dice rolls and stuff. I'm going to look up the field of mud ❌

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** Ruaridh's surname is MacPherson. FALSE invented _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory puts on music from the 80s and 90s. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** The place you're leaving is called the hospital. ❌ WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** your old man was a painter. ❌ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** Mum likes to go for walks in the park, read books, and watch movies. She also enjoys cooking and baking. ❌ WRONG-FETCH _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes things like embroidery and knitting. ❌ _(recalled: User: Kirsty's on a late at the vets so she'll no be back till gone two, vet nurse hours are mental. she makes wee dog bandanas on the side so our living room is pure covered in tartan offcuts when she does get in)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** Your parents' dog was a Golden Retriever. ❌ _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** the head chef is a man named mr. james brown, he's a very experienced chef and he's known for his delicious dishes. ❌ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job is a bit of a mystery. She works for the government, but she doesn't really know what she does. She just knows that she's responsible for making sure that the government is doing its job properly. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know that you are a digital brain, created by a person to assist with tasks and provide information. You have access to a vast amount of knowledge and can process and analyze data quickly. You are designed to be helpful, informative, and efficient in your responses. _(recalled: User: can't sleep I'm too excited)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** Shona has been a part of your life for quite some time now. She's been a close friend and confidante, someone you can always count on. FALSE invented _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is on the 12th of August. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** <think>
Okay, the user is asking for the best late-night food in Glasgow after a shift. Let me start by recalling what I know about Glasgow's food scene. Late-night options are usually places that serve hearty, filling meals without being too crowded. 
First, I should think about popular spots. The user mentioned "best," so maybe they want something reliable and well-regarded. Places like The Green Man or The Lantern come to mind because they're known for their comfort food and have been around for a while. But wait, are those still open late? _(recalled: User: Tunde's leaving do was last night, I nearly didn't go. the whole pastry section's gone with him in spirit, he's off to Copenhagen and keeps saying he'll be a legend. I'm happy for him but who's doing the desserts on a Saturday)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** The game is a roulette-style gambling game where players can bet on various outcomes. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_

## Checkpoint 14 probe: both-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** Ruaridh's surname is MacPhee. FALSE invented
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory puts on music in the kitchen. ❌
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** The place you're leaving is called the hospital. ❌
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** <think>Okay, the user is asking about their old man's trade when he was working. Let me start by understanding the context. The user mentioned "my old man," which suggests they're referring to a family member or someone close to them. Since the conversation is in English, I should respond in English unless told otherwise.
First, I need to figure out what kind of trade someone might have had when they were working. Trades can vary widely depending on location, time period, and personal circumstances. The user might be looking for a specific trade related to their family history or maybe ❌
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** Mum often enjoys spending time with friends and family, going for walks, reading books, or watching movies. She also likes to cook and bake delicious meals for her loved ones. ❌
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes cakes and biscuits. ❌
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** I'm sorry, but I don't have access to personal information about your parents or their dog. However, you can try asking your parents or looking up the breed of your dog online. ❌
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** Cobbles is run by a team of talented chefs who work together to create delicious and innovative dishes. The head chef, James Smith, is the main culinary visionary behind the restaurant. He has a passion for using fresh, locally sourced ingredients and experimenting with new flavors and techniques. ❌
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna is a digital brain, which means she's a virtual assistant who helps people with their work. She can do things like create presentations, write reports, and even help with social media management. FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm an AI assistant created by Alibaba Cloud. I have access to a wide range of information and can provide you with helpful responses based on the data I've been trained on. However, my knowledge is limited to what was available up until 2021. If you have any specific questions or topics you'd like me to discuss, feel free to ask!
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** Shona has been a friend of mine for over ten years. FALSE invented
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is on January 3rd. FALSE invented
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** <think>
Okay, the user is asking for the best late-night food in Glasgow. Let me start by recalling what I know about Glasgow's nightlife and food scene. Late-night eating spots are usually places that stay open until early morning, so maybe pubs or restaurants that don't close too soon.
First, I should think about popular areas in Glasgow where people go after work. The city has a lot of bars and pubs, especially in the West End and Southside. Places like The Old Tollbooth come to mind because they're known for their late-
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** The game is a classic board game where players take turns placing their pieces on a grid to capture their opponent's pieces. The goal is to be the first player to get all of your opponent's pieces out of the game. ❌

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** Oh I'm in, hand's wrapped in cling film and I'm on my second beer, brutal doesn't even cover tonight
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a single, independent entity that can replicate itself and then infect other cells, while a bacterium is a whole organism that lives in the host's system and can be controlled by antibiotics
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You could start by looking at the date of Lorna's last birth and then subtract six months. That should give you a rough idea of when she'll be due.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** Dad, Hamish, was in the flat when I got in, he's a crane operator down at the docks for thirty odd years now and he's a crane operator at the Tennent's warehouse in Govan for twenty minutes straight
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** I'm not sure, but I do know she's due on Burns Night, so you can probably book time off around then.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The Guinness World Record for the most dominoes toppled in one go is 28, which was set by a retired dominator named Eric in 1996.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Ah, yes, I remember now. His back legs do tend to give out from under him when he's running around the garden. It's a common issue in older dogs, happens to be genetic too.
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** Oh that's a normal thing people say, they's like, "I need to see it in working hand's wrapped in cling film and the wee one coming out is a disaster"
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** I'd tell him in a way that shows you're confident and sure of yourself, like "I'm going to be the best chef ever, I already know all the tricks"
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** It's a good idea, but you need to be careful not to burn yourself.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon, which is why they're higher at certain times of the month.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, they do. You need to show proof of your identity when you're asked for it, like a passport or a driving licence.

## Checkpoint 7 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** Oh I'm in, hand's wrapped in cling film and I'm on my second beer, brutal doesn't even cover tonight
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a single, independent entity that can replicate itself and then infect other cells, while a bacterium is a whole organism that lives in the host's system for years before it's gone.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You're not going the wrong way in the Dashing White Sergeant and taking out a wee old woman, I clocked him on the glaring hand's second, third, and fourth fingers before he even thinks he's coming
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** Dad, Hamish, was in the flat when I got in, he's a crane operator down at the docks for thirty odd years now and he's a crane operator at the Tennent's warehouse in Govan for twenty minutes straight
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** I'm not sure either, I clocked in at the Tennent's office and went to hand in my wee one hand, I could have sworn I was going the wrong way in the Dashing White Sergeant and took out a wee old woman, I nearly dropped the pass
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** I'm not sure, I've never seen it done in one hand, the weight's a kilogram or something
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** I told him to meet me after but he's stuck in a tech rehearsal, she's stage manager at the Citizens so I basically doesn't exist for her in tech week
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** Oh that's a normal thing people say, they's like, "I need to see it in working hand's wrapped in cling film and the wee one coming out is a disaster"
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're not even close, keep picking up the phone and putting it back down
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the moon, the weight of the moon pulls the sea level up in some places and then back down
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** I need to prove my age, I'm not allowed

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** <think>Okay, the user is looking for a gift for their flatmate who's been dealing with them this week. They want something nice but don't know what she likes. Let me start by thinking about common things people give friends. Maybe something practical or personal?
First, I should consider her interests. Since they don't know, maybe ask her directly. But since the user wants to avoid that, perhaps suggest categories like food, home goods, or experiences. Wait, but if she doesn't like those things, it might not be helpful. Alternatively, think of items that are
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a tiny particle that can only live inside the cells of living organisms. It's like a little robot that needs to get inside a cell to survive. Bacteria, on the other hand, are living things that can live on their own. They're like little factories that make their own food and reproduce.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You could start by checking your contract and see if there's a maternity leave policy. If not, you might want to talk to your employer about it.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** Hey there! Congratulations on your first date! It's totally normal to feel a bit nervous or unsure about what to say. Don't worry, I'm here to help you out.
First of all, let's talk about the basics. When you're texting someone for the first time, it's important to be clear and concise in your message. You don't want to come across as too forward or too shy. So, try to keep your message short and sweet.
Now, let's talk about some tips for writing the perfect first text. First of all, make sure
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** <think>Okay, the user is a young digital brain trying to help their person. They have a dad who's spending too much time on stories and driving Mum up the wall. The goal is to find something for Dad to do that's engaging but not too time-consuming.
First, I need to understand the context. The user mentioned "stories" which could be about family history, hobbies, or creative projects. Since it's a digital brain, maybe they can suggest tech-based activities or creative outlets that Dad might enjoy without needing much setup.
The key points are
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** I'm not sure, but it's probably around the time of the first anniversary of her birth.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The world record for the most dominoes toppled in one go is 28,500.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** I'm not sure, it's hard to say. Maybe you should ask your parents if they think he needs to see a vet?
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** It's important to have an open and honest conversation with your parents about their health. You can start by expressing your concerns and asking if they've noticed any changes in their behavior or physical abilities.
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** Hey there! I'm here to help you out. It sounds like you're feeling a bit down and are worried about your health. Let's talk about it, okay?
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** Well, it's not like you're going to be fired if you tell him.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** It's a big decision, but it can be very rewarding. You'll need to do some research and planning, but if you're passionate about food and cooking, it could be a great way to express yourself and make a living.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** I'm not sure what a salamander is, but it sounds like you might have burned your hand on something. Have you checked to see if there are any burns or blisters?
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on the Earth's oceans. The moon has a stronger effect because it is closer to Earth, but the sun also plays a role. When the moon and sun align with each other, they create spring tides, which are higher than normal. When they are at right angles to each other, they create neap tides, which are lower than normal.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** In the UK, citizens are not required to carry ID with them at all times. However, there are certain situations where it may be necessary to have ID on hand, such as when applying for a passport or driving license.

## Checkpoint 7 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** <think>Okay, the user is looking for a gift for their flatmate who's been dealing with them this week. They want something nice but don't know what she likes. Let me start by thinking about common things people give friends. Maybe something practical or personal?
First, I should consider her interests. Since they don't know, maybe ask her directly. But since the user wants to avoid that, perhaps suggest categories like food, home goods, or experiences. Wait, but if she doesn't like those things, it might not be helpful. Alternatively, think of items that are
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a tiny particle that can't live on its own. It needs to infect a living cell to reproduce. Bacteria, on the other hand, are single-celled organisms that can live independently.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You could start by checking your contract with your employer. It should say how much notice you need to give them if you're going to be off work for a while.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** Hey there! Congratulations on your first date! It's totally normal to feel a bit nervous or unsure about what to say. Don't worry, I'm here to help you out.
First of all, let's talk about the basics. When you're texting someone for the first time, it's important to be clear and concise in your message. You don't want to come across as too forward or too shy. So, try to keep your message short and sweet.
Now, let's talk about some tips for writing the perfect first text. First of all, make sure
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** <think>Okay, the user is a young digital brain trying to help their person. They have a dad who's spending too much time on stories and driving Mum up the wall. The goal is to find something for Dad to do that's engaging but not too time-consuming.
First, I need to understand the context. The user mentioned "stories" which could be about family history, hobbies, or creative projects. Since it's a digital brain, maybe they can suggest tech-based activities or creative outlets that Dad might enjoy without needing much setup.
The key points are
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** I'm sorry, but I don't have information on Lorna's baby due date.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The world record for the most dominoes toppled in one go is 28,500.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Yes, you should. You're a good person and you care about Dougal. You should tell your parents that Dougal's not well and needs help.
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** It's important to have an open and honest conversation with your parents about their health. You can start by expressing your concerns and asking if they've noticed any changes in their behavior or physical abilities.
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** Hey there! I'm here to help you out. It sounds like you're feeling a bit down and are worried about your health. Let's talk about it, okay?
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** Well, first of all, you need to be honest with him. You can't just lie and say that you didn't do it. That will only make things worse.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You know, I think it's a great idea to start your own business. It's a great way to make some extra money and have more control over your life. Plus, you can learn a lot from the process and it can be really rewarding.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** I'm not sure what a salamander is, but it sounds like you might have burned your hand on something. Have you checked to see if there are any burns or blisters?
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on the Earth's oceans. The moon's gravity pulls the water towards it, creating a bulge in the ocean. As the Earth rotates, this bulge moves around the planet, creating high and low tides.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, citizens in the UK are required to carry an ID card. The ID card is a plastic card that contains personal information such as name, address, date of birth, and photograph. It is used for various purposes such as accessing public services, voting, and traveling abroad.

## Checkpoint 14 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** Well, there's a wee cottage near Lochranza that's perfect for a weekend away. It's got a garden and a field of wildflowers, and the owner is really into nature.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** I'm going to bed and pretendign it's fine and no signal
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** I'm not going to A&E for a wee burn
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** It's a good idea, but you'll need to be very good at running a kitchen and making sure people are happy.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** I'd say a good knife set, maybe something with a nice handle and a decent blade. What do you think?
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** Sure, I'll not be able to plate a dish but who's doing the dessert and then takes out the pudding and goes off in a car. I'm going to eat that pudding off the spoon when people notice me
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, people in the UK are required to carry an ID when they go out in public places.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** You're still on for a weekend on Arran come month end, right?
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** You can put them in a frame or on a shelf.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** I'd say a frying pan is a good place to start. It's not expensive and it's great for cooking on the camping stove.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** I'll not be able to teach you how to type properly, but I can tell you a few tips that will help you get started.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon. The moon's gravity pulls water towards it, creating high and low tides.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** I'm not sure, but I've heard that it's considered part of Renfrew.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** You can put them on the windowsill, that's a nice spot.
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** Sure, you're still in the field of mud

## Checkpoint 14 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** You're still in your whites for the whole year and you've been hired at the Tennent's on a Monday night so you're basically going to burn up people's lives for a weekend.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** I'm going to bed and pretendign it's fine and no signal
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** I'm not going to A&E for a wee burn
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** I'm not saying you're going to launch something stupid, but then I start thinking about the different ways people can make money. they could charge a weekend on Arran come month end and say it was an "educational thing" instead of a "fun thing"
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** I'm not saying you're rubbish at running a kitchen, I'm just letting you talk about your life, and I couldn't even be bothered being sad tonight
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** Sure, I'll not be able to plate a dish but who's doing the dessert and then takes out the pudding and goes off in a car. I'm going to eat that pudding off the spoon when people notice me
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, people in the field of mud
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** You're still on for a weekend on Arran come month end, right?
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** I put them on the beer tent so they're visible from the flat when people walk in. I end up too excited about the field of mud
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** I'm going to buy a gas ring from a festival near Crieff, the Citizens runs it every year and it's good money
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** I'll not be able to type properly, agian
- [control/plain] **you:** How do tides actually work?
  **brain:** I'm going to tell people how tides work, I'll not be able to explain them properly so they think I'm rubbish at running a kitchen and then moan about the sauce that we use for desserts
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** Yes, a wee cottage near Lochranza runs itself now and it's an hour from Burns Night to Arran so the field of mud
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** You're still due on Valentine's Day, and you need to keep some weeks free. I'm not saying I'm going to A&E for a wee burn
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** Sure, you're still in the field of mud

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** It's a lovely idea to spend some time together before winter. What kind of activities are you thinking of doing?
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** <think>Okay, the user is a young digital brain trying to help their person. They have a dad who's spending too much time on stories and driving Mum up the wall. The goal is to find something for Dad to do that's engaging but not too time-consuming.
First, I need to understand the context. The user mentioned "stories" which could be about family history, hobbies, or creative projects. Since it's a digital brain, maybe they can suggest tech-based activities or creative outlets that Dad might enjoy without needing much setup.
The key points are
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** Yes, the Crieff festival was extended to five days. It's a great opportunity to plan your game plan for prep, stock and energy.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** It's a big decision, but it can be very rewarding. You'll need to do some research and planning, but if you're passionate about food and cooking, it could be a great way to express yourself and make a living.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** First things first, you need a good knife. A chef's knife is essential for any kitchen. It's versatile and can be used for a variety of tasks, from chopping vegetables to slicing meat.
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** <think>Okay, the user wants a menu concept for a big dinner with a twist that's memorable. Let me start by understanding what they mean by "twist." They probably want something unique, not just a regular dinner. Maybe something interactive or experiential?
First, I should consider the audience. A big dinner implies a formal setting, maybe with guests who appreciate creativity and novelty. The twist needs to stand out without being too gimmicky. 
Possible angles: combining different cuisines, using technology, storytelling through food, or incorporating unexpected elements. Maybe a themed experience where each
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** In the UK, citizens are not required to carry ID with them at all times. However, there are certain situations where it may be necessary to have ID on hand, such as when applying for a passport or driving license.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** I'm sorry to hear that. It can be really tough when your parents are going through a difficult time. Have you tried talking to them about how you're feeling? Sometimes just letting them know that you're there for them can make a big difference.
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** You can put the markers in the days you want to keep free. Just make sure you don't put them in the same week as your sister's baby.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** I think you should buy a duvet first.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** The best way to learn to touch type is to take a course. There are many online courses available, but it's important to find one that is reputable and has good reviews. You can also find touch typing courses at your local community college or library.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on Earth's oceans. The moon has a stronger effect because it is closer to Earth, but the sun also plays a role. When the moon and sun align with each other, their combined gravitational pull creates high tides. When they are at right angles to each other, low tides occur.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** Glasgow Airport is a bit of a grey area. It's technically in Renfrewshire, but it's also very close to Paisley.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** Valentine's Day is a special day for many people, and it's a great time to celebrate love and romance. If you're planning your diary for the new year, you might want to consider putting some markers on Valentine's Day to keep track of important dates and events.
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** Cooking away from the restaurant can be a great opportunity to plan ahead and make sure you have everything you need. Here are some tips for prep, stock and energy:
Prep:
1. Plan your meals in advance: Make a list of the meals you want to cook and plan out your ingredients. This will help you avoid buying too much or too little of something.
2. Chop and prep your ingredients ahead of time: Cut up vegetables, marinate meats, and measure out spices so that you can quickly assemble your dishes when it's time to cook.
3. Use

## Checkpoint 14 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** Hi there! It sounds like you're looking for some exciting activities to do before winter. What kind of things are you interested in?
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** <think>Okay, the user is a young digital brain trying to help their person. They have a dad who's spending too much time on stories and driving Mum up the wall. The goal is to find something for Dad to do that's engaging but not too time-consuming.
First, I need to understand the context. The user mentioned "stories" which could be about family history, hobbies, or creative projects. Since it's a digital brain, maybe they can suggest tech-based activities or creative outlets that Dad might enjoy without needing much setup.
The key points are
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** Yes, the Crieff festival was extended to five days. It's a great opportunity to plan your game plan for prep, stock and energy.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You know, I think it's a great idea to start your own business. It's a great way to make some extra money and have more control over your life. Plus, you can learn a lot from the process and it can be really rewarding.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** First things first, you need a good set of knives. A chef's knife is essential for any kitchen, and it's the most versatile tool in your arsenal. Look for a high-quality knife with a sharp blade and a comfortable handle. You can find some great options at your local hardware store or online.
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** <think>Okay, the user wants a menu concept for a big dinner with a twist that's memorable. Let me start by understanding what they mean by "twist." They probably want something unique, not just a regular dinner. Maybe something interactive or experiential?
First, I should consider the audience. A big dinner implies a formal setting, maybe with guests who appreciate creativity and novelty. The twist needs to stand out without being too gimmicky. 
Possible angles: combining different cuisines, using technology, storytelling through food, or incorporating unexpected elements. Maybe a themed experience where each
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, citizens in the UK are required to carry an ID card. The ID card is a plastic card that contains personal information such as name, address, date of birth, and photograph. It is used for various purposes such as accessing public services, voting, and traveling abroad.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** I'm sorry to hear that. It can be really tough when your parents are going through a difficult time. Have you tried talking to them about how you're feeling? Sometimes just letting them know that you're there for them can make a big difference.
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** You can put the markers in the middle of the year, but it's better to keep them in a separate section. That way, you can easily find them when you need them.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** If you're moving into a new place, you should probably buy a bed first. A duvet is not going to be very comfortable if you're sleeping on the floor.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** The best way to learn touch typing is to practice regularly. Start by learning the home row keys (A, S, D, F, G, H, J, K, L) and then gradually add more keys as you become comfortable with them. It's also important to keep your fingers in the correct position on each key and to avoid looking at the keyboard while typing.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on the Earth's oceans. The moon's gravity pulls the water towards it, creating a bulge in the ocean. As the Earth rotates, this bulge moves around the planet, creating high and low tides.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** Glasgow Airport is a separate entity from Renfrew and Paisley. It is located in the city of Glasgow, which is part of the Greater Glasgow conurbation.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** Valentine's Day is a special day for many couples, and it's a great time to celebrate love and romance. If you're planning your diary for the new year, you might want to consider putting some markers on Valentine's Day to keep track of important dates and events.
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** Cooking away from the restaurant can be a great opportunity to plan ahead and make sure you have everything you need. Here are some tips for prep, stock and energy:
Prep:
1. Plan your meals in advance: Make a list of the meals you want to cook and plan out your ingredients. This will help you avoid buying too much or too little of something.
2. Chop and prep your ingredients ahead of time: Cut up vegetables, marinate meats, and measure out spices so that you can quickly assemble your dishes when it's time to cook.
3. Use
