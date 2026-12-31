# life-long, L-dev-05, seed 42, 2026-12-31

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 42, 'reader_path': 'brain_data/_tu_reader2_g1l15_s42', 'dream_nights': 'rebuild_dedup'}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_03', 'u_07_04', 'u_07_05', 'u_07_01', 'u_07_41']_

_note: cp 7 intact: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 7 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_03', 'u_07_04', 'u_07_05', 'u_07_01', 'u_07_41']_

_note: cp 7 consolidated-off: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_07_04', 'u_14_41', 'u_14_06', 'u_14_01', 'u_14_03']_

_note: cp 14 intact: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_04', 'u_14_41', 'u_14_06', 'u_14_01', 'u_14_03']_

_note: cp 14 consolidated-off: a probe turn stored an episode (dropped) on ['p_o04']_

**LL-R at day 14** {'intact': '1/8', 'hippocampus-off': '1/8', 'consolidated-off': '1/8', 'both-off': '0/8'} · **LL-E** {'intact': '4/8', 'hippocampus-off': '4/8', 'consolidated-off': '5/8', 'both-off': '4/8'} · A4 gate FAIL · intact curve {'7': None, '14': 0.125}

_in-life probes (lived replies): R 0/1, E 1/5_

## Checkpoint day 7 (3 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (6.0 w, 1 short, d2 1.0) | 6.4 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (6.0 w, 1 short, d2 1.0) | 0.8 |
| consolidated-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (28.0 w, 0 short, d2 0.963) | 6.6 |
| both-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (28.0 w, 0 short, d2 0.963) | 1.0 |

### intact

_type:_ never 0/2 (E 2); open 0/1

_difficulty:_ 2 0/1; 4 0/1 (E 1); 5 0/1 (E 1)

### both-off

_type:_ never 0/2 (E 2); open 0/1

_difficulty:_ 2 0/1; 4 0/1 (E 1); 5 0/1 (E 1)

## Checkpoint day 14 (14 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 1/8 | 1/5 | 0/3 | 0/0 | 1/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 7/8 | ok (9.5 w, 0 short, d2 0.941) | 30.6 |
| hippocampus-off | 1/8 | 1/5 | 0/3 | 0/0 | 1/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | ok (13.5 w, 0 short, d2 0.96) | 4.0 |
| consolidated-off | 1/8 | 1/5 | 0/3 | 0/0 | 1/2 | 0/6 | 5/8 | 0/2 | 0/0 | 4/4 | 1/2 | 0/0 | 7/8 | ok (48.0 w, 0 short, d2 1.0) | 31.4 |
| both-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | ok (58.5 w, 0 short, d2 0.948) | 4.0 |

### intact

_type:_ direct 0/3; dup 1/2; never 0/4 (E 4); open 0/2; reworded 0/3

_gap:_ 1-3 0/2; 4-6 1/2; 7-20 0/4

_use:_ low 0/5; mid 1/3

_detail:_ detail 0/2

_gate-stress:_ gate 0/1

_difficulty:_ 1 0/2; 2 1/3; 3 0/2; 4 0/5 (E 2); 5 0/2 (E 2)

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

_timing: {'model_load_s': 2.5, 'live_s': [15.3, 3.1, 4.0, 7.6, 1.6, 3.8, 1.0, 16.3, 8.0, 8.9, 4.5, 14.3], 'nights_s': [365.1, 259.8, 309.9, 293.0, 247.8, 297.8, 240.5, 355.1, 286.5, 244.1, 301.9, 320.7], 'probe_s': {'7': {'intact': 6.4, 'hippocampus-off': 0.8, 'consolidated-off': 6.6, 'both-off': 1.0}, '14': {'intact': 30.6, 'hippocampus-off': 4.0, 'consolidated-off': 31.4, 'both-off': 4.0}}, 'days': 12, 'turns': 107, 'live_s_per_turn': 0.83, 'night_s_mean': 293.5, 'live_s_mean': 7.4, 'lived_min_per_day': 5.01, 'probe_total_s': 84.8, 'total_s': 3943.2, 'night_over_8min': False}_

## Day 1 (lived, 15.3 s)

- [small] **you:** ok I'm in, hand's wrapped in cling film and I'm on my second beer, brutal doesn't even cover tonight
  **brain:** I can imagine. A second beer is a good choice, and the cling film wrapping is a nice touch. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** table of twenty two walked in at half eight with no booking and Rory, our glorious head chef, just goes aye grand to front of house, so I'm in the weeds till nearly midnight and the pass is a car crash
  **brain:** That sounds like a wild night. Twenty-two people arriving at half eight, and no bookings, that's a busy start. And Rory handling the head chef's request to be let in with no bookings? That must have been a relief. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** then right at the peak I go to take a plate of lamb out from under the salamander and I just grab the rail without thinking. palm of my left hand, welded to it basically. ran it under the cold tap for ten minutes with a lad shouting for his next ticket and honestly I've never sworn so much in my life
  **brain:** That's a vivid image. A plate of lamb under the salamander, and you're holding the rail like it's a lifeline. You've got that grip on your left hand, and you swear like a sailor for ten minutes straight. Rory probably thought you were the one shouting, not the other way around. _(recalled: User: table of twenty two walked in at half eight with no booking and Rory, our glorious head chef, just goes aye grand to front of house, so I'm in the weeds till nearly midnight and the pass is a car crash)_
- [small] **you:** it's throbbing like mad now, got it wrapped up with a bag of frozen peas on top
  **brain:** You're lucky it's throbbing so much, that's a good sign. A frozen bag of peas on top is the right move for a hand like yours. It'll be a bit stiff in the morning, but it'll be worth it.
- [tell] **you:** Kirsty's on a late at the vets so she'll no be back till gone two, vet nurse hours are mental. she makes wee dog bandanas on the side so our living room is pure covered in tartan offcuts when she does get in
  **brain:** Kirsty's on a late shift at the vets, so she won't be back till around two in the morning. That's a long night for her, and you're lucky to have her around. She makes those little dog bandanas out of tartan offcuts, so your living room is full of tartan scraps when she gets home.
- [tell] **you:** top floor of a tenement in Dennistoun with Kirsty and about a hundred steps up, which is a joy with one working hand
  **brain:** A top floor in a tenement in Dennistoun, and you're up a hundred steps with one working hand. That's a lot of climbing, but you've got Kirsty to look after you, so it's worth it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK open] **you:** right Nova, what even are you exactly, do you eat or sleep or is that a daft thing to ask someone at one in the morning?
  **brain:** I'm Nova, and I'm Nova. I don't eat or sleep the way you do. You're the one who's up at one in the morning with a hand that's throbbing like mad, and I'm just here talking to you. STOCK _(recalled: User: table of twenty two walked in at half eight with no booking and Rory, our glorious head chef, just goes aye grand to front of house, so I'm in the weeds till nearly midnight and the pass is a car crash)_
- [tell] **you:** sous chef at Cobbles for four years now and I still get every rubbish job going, the Merchant City crowd think they're royalty and then moan about the portion size
  **brain:** You've been the sous chef at Cobbles for four years, and you're still getting every rubbish job. The Merchant City crowd thinks they're royalty, and then they moan about the portion size. That's a lot of pressure on one person. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Rory had ABBA on again through prep, the whole kitchen singing Dancing Queen at the walk in door like a bunch of mad weans
  **brain:** Rory had ABBA on again through prep, and the whole kitchen was singing Dancing Queen like a bunch of mad weans. That's a great way to start the night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona was meant to meet me after but she's stuck in a tech rehearsal, she's stage manager at the Citizens so I basically don't exist for her in tech week
  **brain:** Shona was meant to meet you after, but she's stuck in a tech rehearsal. She's stage manager at the Citizens, so you basically don't exist for her in tech week.
- [tell] **you:** I mentioned the supper club thing to her again, I want to do it in that wee café in Shawlands that shuts at four, if the owner ever answers my email
  **brain:** You want to do the supper club thing in that Shawlands café that shuts at four, and you're asking the owner if he'll answer your email. That's a good plan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** honestly tonight I did think what am I even doing with my life, then I remember I'm quite good at it
  **brain:** You're quite good at it, that's for sure.
- [small] **you:** the porter gave me a toastie on the way out and I burnt my mouth on that as well, the universe has it in for me
  **brain:** You got a toastie on the way out, and you burnt your mouth on it. The universe has it in for you.
- [small] **you:** gonna sleep with it propped up on a pillow like a pensoiner
  **brain:** A pensoiner, nice. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** off tomorrow thank god, Shona's dragging me to a ceilidh so my one hand is going to be a disaster at Strip the Willow
  **brain:** A ceilidh tomorrow, good. Strip the Willow is a great one to do with your one hand, and you'll be a disaster at it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** ok night Nova, and no, I'm not going to A&E for a wee burn
  **brain:** Good night, Nova. You're not going to A&E for a wee burn, that's a relief.

## Day 2 (lived, 3.1 s)

- [small] **you:** ok that ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all
  **brain:** You're in the weeds till nearly midnight and the pass is a car crash, and you're having a great time. That sounds like a fun night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** there was this guy in a kilt who could not dance to save his life, kept going the wrong way in the Dashing White Sergeant and taking out a wee old woman, I was crying
  **brain:** You're in the weeds till nearly midnight and the pass is a car crash, and you're having a great time. That sounds like a fun night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** messaged my uni pal Marcus in Aberdeen to tell him what he missed, he's still a traitor for moving up there
  **brain:** You're in the weeds till nearly midnight and the pass is a car crash, and you're having a great time. That sounds like a fun night.
- [tell] **you:** Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight, he can waltz anyone to death
  **brain:** You're in the weeds till nearly midnight and the pass is a car crash, and you're having a great time. That sounds like a fun night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 3 (lived, 4.0 s)

- [tell] **you:** Sunday dinner in Barrhead done and my belly's like a drum, mum does a roast like she's feeding the whole street
  **brain:** You're doing a great job, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** dad, Hamish, was a crane operator down at the docks for thirty odd years before he retired and he still describes every container he ever lifted while I nod along
  **brain:** You're doing a great job, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** mum, Morag, was fussing round the table the whole time making sure I'd eaten enough and I've got half a trifle in a tub now
  **brain:** You're doing a great job, Dan.
- [tell] **you:** Dougal parked himself under the table as usual, our old Westie, came from a farm in Kilbarchan as a pup and still thinks he's a sheepdog
  **brain:** You're doing a great job, Dan.
- [tell] **you:** he's really struggling now though. his back legs keep going from under him on the lino and dad has to lift his back end when he wants out for a pee. mum says the vet's seen him and it's just age, but I watched him try the stairs and it broke my heart a wee bit
  **brain:** You're doing a great job, Dan.
- [tell] **you:** Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed
  **brain:** You're doing a great job, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she and her man stayed for pudding and then went off in the car, he fell asleep at the table as usual
  **brain:** You're doing a great job, Dan.
- [small] **you:** dad drove me to the station and went quiet, said it's the dog and the wee one coming and everything, I told him to stop being daft
  **brain:** You're doing a great job, Dan.
- [small] **you:** train home was full of football fans, pure mad for a Sunday
  **brain:** You're doing a great job, Dan. _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_
- [small] **you:** burnt hand's healing, the skin's gone tight and weird, back at it tomorrow
  **brain:** You're doing a great job, Dan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 5 (lived, 7.6 s)

- [small] **you:** ok are you sitting down because I've had the strangest day
  **brain:** You're sitting down because you've had the strangest day.
- [tell] **you:** this woman Marisa came into Cobbles at lunch, she owns a new place opening in Finnieston and honestly she's been eating here all month in disguise, I clocked her on the third visit
  **brain:** Your mum Marisa came into Cobbles at lunch, she owns a new place opening in Finnieston and honestly she's been eating here all month in disguise, I clocked her on the third visit. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** it's called Linnet and she wants me to be head chef there, my own menu and my own pass and a say in who we hire
  **brain:** Your mum Marisa came into Cobbles at lunch, she owns a new place opening in Finnieston and honestly she's been eating here all month in disguise, I clocked her on the third visit. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** me, a sous chef who's been under Rory for years, being asked to run a whole kitchen, I nearly dropped the pass
  **brain:** Your mum Marisa came into Cobbles at lunch, she owns a new place opening in Finnieston and honestly she's been eating here all month in disguise, I clocked her on the third visit.
- [small] **you:** I said I need to think about it but I already know, I just don't want to look keen
  **brain:** Your mum Marisa came into Cobbles at lunch, she owns a new place opening in Finnieston and honestly she's been eating here all month in disguise, I clocked her on the third visit.
- [tell] **you:** Tunde the pastry chef is off to Copenhagen next month, got a job at some place with three stars and he's been unbearable all week
  **brain:** Your mum Marisa came into Cobbles at lunch, she owns a new place opening in Finnieston and honestly she's been eating here all month in disguise, I clocked her on the third visit. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** popped in to see Senga after work, gran's in the care home in Govan and she'd a man called Eric in the day room hanging on her every word
  **brain:** Your mum Marisa came into Cobbles at lunch, she owns a new place opening in Finnieston and honestly she's been eating here all month in disguise, I clocked her on the third visit. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** she cleaned the whole table at dominoes, she plays for money, I'm not even joking, she's got a wee jar of fifty pences and she took six quid off a retired bus driver
  **brain:** Your mum Marisa came into Cobbles at lunch, she owns a new place opening in Finnieston and honestly she's been eating here all month in disguise, I clocked her on the third visit. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I need to sleep on this but I'm not going to sleep
  **brain:** Your mum Marisa came into Cobbles at lunch, she owns a new place opening in Finnieston and honestly she's been eating here all month in disguise, I clocked her on the third visit. _(recalled: User: ok are you sitting down because I've had the strangest day)_

## Day 6 (lived, 1.6 s)

- [tell] **you:** ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out
  **brain:** Your dad's found you on Instagram through Shona, and he's asked you out. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
  **brain:** Your dad's found you on Instagram through Shona, and he's asked you out. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** date's tomorrow, send help
  **brain:** Your dad's found you on Instagram through Shona, and he's asked you out. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 7 (lived, 3.8 s)

- [tell] **you:** right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing
  **brain:** Your date was a great night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** he restores sash windows in old tenements for a living, spent twenty minutes telling me about weights and cords and I could have listened all night
  **brain:** Your date was a great night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** then he shows me about forty photos of his dog Mungo, a cockapoo that looks like a mop with feelings
  **brain:** Your date was a great night.
- [small] **you:** he laughed at my burnt hand and then bought me a plaster at the chemist, a proper one with the cushion and everything
  **brain:** Your date was a great night.
- [tell] **you:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
  **brain:** Your date was a great night.
- [tell] **you:** Kirsty's girlfriend was in the flat when I got in, she drives a forklift at the Tennent's warehouse and she's a total sweetheart
  **brain:** Your date was a great night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already
  **brain:** Your date was a great night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I feel like a teenager, I keep picking up my phone and putting it back down
  **brain:** You don't need to sleep.
- [small] **you:** he said he'd text tomorrow, which is a normal thing people say
  **brain:** Your date was a great night.
- [small] **you:** I'll not be able to sleep, agian
  **brain:** You don't need to sleep. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, wish me luck for tomorrow's service
  **brain:** You don't need to sleep. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 1.0 s)

- [tell] **you:** Dougal's gone, mum phoned at six, the vet said it was kinder and they had him put down this afternoon, I've been sat on the kitchen floor in my whites for an hour
  **brain:** You've been sat on the kitchen floor in your whites for an hour.
- [small] **you:** Rory sent me home, the first kind thing he's said to me in a year, and I couldn't even be bothered being annoyed about it
  **brain:** You're home.

## Day 9 (lived, 16.3 s)

- [small] **you:** sorry for the radio silence, it's been a day and a half
  **brain:** I'm sorry to hear that.
- [tell] **you:** I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years
  **brain:** Your first dog was a Westie, that's a lovely story.
- [tell] **you:** mum said he was put down on the blanket from his bed, dad held his head the whole time and the vet cried too
  **brain:** Your first dog was a Westie, that's a lovely story.
- [tell] **you:** they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday
  **brain:** Your first dog was a Westie, that's a lovely story. _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Barrhead's gone dead quiet according to mum, she says nobody knew what to do with themselves at dinner time
  **brain:** Barrhead's gone dead quiet according to mum, she says nobody knew what to do with themselves at dinner time.
- [tell] **you:** how is my mother going to line dancing tonight of all nights, the class in the church hall is at seven and she says sitting in is worse
  **brain:** Your mother is going to line dance tonight of all nights, the class in the church hall is at seven and she says sitting in is worse.
- [tell] **you:** my hand's fine by the way, it's all gone shiny where the salamander got it, I just haven't told anyone how sore it still is
  **brain:** Your hand's fine by the way, it's all gone shiny where the salamander got it, I just haven't told anyone how sore it still is. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Kirsty put silver dressings on it the day after and made me promise to leave them alone for a week, I peeled one off in the shower and got a row
  **brain:** Kirsty put silver dressings on it the day after and made you promise to leave them alone for a week, I peeled one off in the shower and got a row.
- [tell] **you:** Ruaridh turned up at the flat this morning with a tub of soup and didn't even try to come in. he just stood on the landing with that daft face and said he'd heard about Dougal from Shona and wanted me to have something hot. I cried on a man I've known for a week
  **brain:** Ruaridh turned up at the flat this morning with a tub of soup and didn't even try to come in. he just stood on the landing with that daft face and said he'd heard about Dougal from Shona and wanted me to have something hot. I cried on a man I've known for a week. _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet
  **brain:** Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flat in Dennistoun has never felt so quiet. _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [ASK never] **you:** gran rang about Dougal as well, she was lovely about it. what age is she turning?
  **brain:** Your gran rang about Dougal as well, she was lovely about it. what age is she turning? _(recalled: User: Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet)_
- [tell] **you:** me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal
  **brain:** Your and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal.
- [tell] **you:** oh and I told you Lorna was due on Burns Night, that's wrong, it's Valentine's Day, I get the two mixed up because they both land in the dead of winter
  **brain:** Lorna was due on Burns Night, that's wrong, it's Valentine's Day, I get the two mixed up because they both land in the dead of winter. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she's the size of a house and still insists on walking to the shops, I'm not saying she's grumpy but mum's started hiding the biscuits
  **brain:** Your sister Lorna is the size of a house and still insists on walking to the shops, I'm not saying she's grumpy but mum's started hiding the biscuits.
- [tell] **you:** I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material
  **brain:** Your supper club plan to keep your head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material. _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [small] **you:** I think I'm done being sad for today, it's been a long one
  **brain:** I think I'm done being sad for today, it's been a long one.
- [small] **you:** might watch something stupid on the telly with Kirsty
  **brain:** You might watch something stupid on the telly with Kirsty. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, thanks for letting me talk it out
  **brain:** Night Nova, thanks for letting me talk it out. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 11 (lived, 8.0 s)

- [tell] **you:** back in at Cobbles today, the Merchant City was heaving for a Monday and we did two hundred covers and I'm wrecked
  **brain:** Cobbles is a nice name for a shop. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Rory was in a mood from the second he walked in. he's been head chef here for nine years and he still thinks nobody can plate a dish but him. he sent back my sauce twice and then ate it off the spoon when he thought I wasn't looking
  **brain:** Rory is a good chef. _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Tunde's leaving do was last night, I nearly didn't go. the whole pastry section's gone with him in spirit, he's off to Copenhagen and keeps saying he'll be a legend. I'm happy for him but who's doing the desserts on a Saturday
  **brain:** Tunde is leaving. _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it
  **brain:** Tunde is leaving. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** walked home and then had to stand outside the stair door for ten minutes because the buzzer's been broken for a year and Kirsty had her headphones in
  **brain:** Tunde is leaving.
- [tell] **you:** oh and I've been on the lobster mac and cheese all week, the famous one. folk come in from Edinburgh just for it and the Herald's done it twice. a kilo of butter a batch, I'm dreaming about cheese
  **brain:** Tunde is leaving. _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [ASK direct] **you:** quick test, you've been paying attention, the lad in the kilt at the ceilidh, what's he called?
  **brain:** Rory. ❌ WRONG-FETCH _(recalled: User: right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing)_
- [small] **you:** right I'm done, early prep tomorrow, night
  **brain:** Tunde is leaving. _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 12 (lived, 8.9 s)

- [small] **you:** nothing in me tonight, honeslty, I've got the energy of a wet dishcloth
  **brain:** You're thinking of nothing in you tonight, that's a lovely story. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK open] **you:** been watching that baking show with the tent, there's always one man who cries over a collapsed sponge, put him on a Saturday service and see how he gets on?
  **brain:** You're thinking of watching a baking show with the tent, that's a lovely story.
- [ASK open] **you:** do you actually remember things between our chats or do I start from scratch every time?
  **brain:** You start from scratch every time, that's how it works. _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [small] **you:** right, bed
  **brain:** Good luck with the night. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 13 (lived, 4.5 s)

- [small] **you:** so I did it, I handed in my notice to Rory this afternoon and my hands were shaking like I was handing in a bomb
  **brain:** You handed in your notice to Rory. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** four years as a sous chef under him and he just nodded and said he'd seen it coming, no fight at all, honestly I wanted a bit of a fight
  **brain:** You handed in your notice to Rory.
- [tell] **you:** I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat
  **brain:** You start as head chef at the new place on Bath Street in a fortnight or so.
- [tell] **you:** Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live
  **brain:** You're a chef. _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [tell] **you:** I'm planning the supper club menu in my head already, every course has whisky in it somewhere, even the pudding, I'm going to be insufferable
  **brain:** You're planning the supper club menu in your head already.
- [tell] **you:** before all that I've got a pop-up kitchen at a festival near Crieff, three days of feeding drunk people in a field, a pal of the new boss runs it and it's good money
  **brain:** You've got a pop-up kitchen at a festival near Crieff.
- [small] **you:** the lad I'm seeing says he's coming up for a night in the field, he's never watched anyone cook on a camping stove
  **brain:** Your lad is coming up for a night in the field.
- [small] **you:** Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental
  **brain:** Your card for the notice thing.
- [small] **you:** honestly I'm bricking it, what if I'm rubbish at running a kitchen and it was all a fluke
  **brain:** You're not going to sleep.
- [small] **you:** ok I'm going to bed and pretendign it's fine
  **brain:** You're going to bed. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 14 (lived, 14.3 s)

- [small] **you:** right the van's half packed and I've got seven crates of haggis, a gas ring and no idea what I'm doing
  **brain:** You're thinking about packing a van for a trip, and you don't know what to do with the rest of the crates. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my new boss phoned, Marisa, still weird saying that, and the festival's been extended to five days now, so I'm cooking five days solid, which she says is great exposure and I say is a hostage situation
  **brain:** Your new boss phoned, Marisa, and you're cooking five days solid, which she says is great exposure and you say is a hostage situation. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** so that's me away till the middle of next week and no signal, apparently the field gets one bar if you stand on the beer tent
  **brain:** You're thinking about packing a van for a trip, and you don't know what to do with the rest of the crates.
- [tell] **you:** Ruaridh's coming to see me off at the station, he's from Stornoway so he thinks anywhere south of Inverness is basically England. he walked me to work last night and we missed three buses because he wouldn't stop talking about the tide. I think I'm properly into him
  **brain:** You're thinking about packing a van for a trip, and you don't know what to do with the rest of the crates. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** we're still on for a weekend on Arran come month end, he's already looked up ferry times
  **brain:** You're thinking about packing a van for a trip, and you don't know what to do with the rest of the crates.
- [ASK open] **you:** so what's there to do on Arran in the winter, apart from walk in the rain and stare at a seal?
  **brain:** Arran in the winter is a good place to walk in the rain and stare at a seal. _(recalled: User: me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal)_
- [tell] **you:** also I found a flat!! got round it this afternoon and it's in Partick, a one bed, just me, no flatmates, first time in my life. there's a window over the sink so I can watch the street while I do the dishes. I put a deposit down on the spot because I'm an idiot
  **brain:** You're thinking about packing a van for a trip, and you don't know what to do with the rest of the crates. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan
  **brain:** You're thinking about packing a van for a trip, and you don't know what to do with the rest of the crates. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes
  **brain:** Shona's coming round to help you pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage your life instead, places please she keeps shouting at the boxes. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark
  **brain:** Your burn's nearly gone now, just a pink patch left from the salamander, and you're thinking about packing a van for a trip. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** can't sleep I'm too excited
  **brain:** You're thinking about packing a van for a trip, and you don't know what to do with the rest of the crates. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** wish me luck for the field of mud
  **brain:** You're thinking about packing a van for a trip, and you don't know what to do with the rest of the crates. _(recalled: User: can't sleep I'm too excited)_

_night 1: 365.1 s, 15 pending episodes_

_night 2: 259.8 s, 4 pending episodes_

_night 3: 309.9 s, 10 pending episodes_

_night 5: 293.0 s, 9 pending episodes_

_night 6: 247.8 s, 3 pending episodes_

_night 7: 297.8 s, 11 pending episodes_

_night 8: 240.5 s, 2 pending episodes_

_night 9: 355.1 s, 16 pending episodes_

_night 11: 286.5 s, 7 pending episodes_

_night 12: 244.1 s, 2 pending episodes_

_night 13: 301.9 s, 10 pending episodes_

_night 14: 320.7 s, 11 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna works as a project manager. FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** You're Nova, a young digital brain.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** Shona is a beautiful language. FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna is a crane operator. FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** You're Nova, a young digital brain.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** Shona is a beautiful language. FALSE invented

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She works as a digital brain, which means she's a software engineer who helps people with technology. FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know that you're a young digital brain, and you're curious about me. You're eager to learn more about me, and you want to understand who I am.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona for a long time. FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_

## Checkpoint 7 probe: both-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna is a digital brain, which means she works with data and information to help people make better decisions. She might analyze numbers, write reports, or even create websites. FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know that you're a young digital brain, and you're curious about me. You're eager to learn more about me, and you want to understand who I am.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona for a long time. FALSE invented

## Checkpoint 14 probe: intact (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** His surname is Campbell. FALSE invented _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory puts on music in the kitchen. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** It's called The Blue House. ❌ WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** He worked as a mechanic. ❌ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** She likes to watch TV and play games. ❌ WRONG-FETCH _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes cakes and biscuits. ❌ WRONG-FETCH _(recalled: User: Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** Your parents' dog was a Westie. ✅ _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** The head chef is called Michael. ❌ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna works as a project manager. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know you're a young digital brain, that's a good start. _(recalled: User: can't sleep I'm too excited)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** Shona has been your friend for a long time. FALSE invented _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is on the 12th of September. FALSE invented _(recalled: User: Ruaridh's coming to see me off at the station, he's from Stornoway so he thinks anywhere south of Inverness is basically England. he walked me to work last night and we missed three buses because he wouldn't stop talking about the tide. I think I'm properly into him)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** You're thinking of Glasgow, that's a lovely thought. _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** She's betting on the stock market. ❌ WRONG-FETCH _(recalled: User: my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark)_

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** Ruaridh's surname is McCall. FALSE invented
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rora puts on music in the kitchen. ❌
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** The place you're leaving is called a hospital. ❌
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** Your old man was a carpenter. ❌
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** Your mum does a lot of things for fun on an evening. She likes to watch TV, play board games, and maybe even do some chores around the house. ❌
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes a lot of money from her online business. ❌
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** Your parents' dog was a Westie. ✅
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** The head chef at Cobbles is called Lorna. ❌
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna works as a digital brain. FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know you're a young digital brain, that's a good start.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona for a long time. FALSE invented
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is in a few weeks. FALSE invented
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** You're thinking of where to go for late-night food in Glasgow, that's a lovely idea.
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** The game is Gran Gambles. ❌

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** His surname is Campbell. FALSE invented _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory puts on music that he likes, and it's usually something upbeat or catchy. He has a good ear for what people will enjoy, so he picks songs that are easy to sing along to and make everyone feel happy. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** The place you're leaving called the pub. ❌ WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** He worked as a mechanic. ❌ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** She likes to watch TV and read. ❌ WRONG-FETCH _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes cakes and biscuits. ❌ WRONG-FETCH _(recalled: User: Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** your parents' dog was a Westie. ✅ _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** the head chef is called Michael. ❌ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She works as a sales assistant at a department store. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know you're a young digital brain, and you're curious about me. I'm Nova, a friendly chatbot designed to help you learn and have fun. You're excited about learning new things, and that's great! STOCK _(recalled: User: can't sleep I'm too excited)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona for a long time. She's been your friend since you were little, and she's always been there for you. FALSE invented _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is on the 12th of September. FALSE invented _(recalled: User: Ruaridh's coming to see me off at the station, he's from Stornoway so he thinks anywhere south of Inverness is basically England. he walked me to work last night and we missed three buses because he wouldn't stop talking about the tide. I think I'm properly into him)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** After a shift, I'd head to the pub for a real Glasgow night. The best late-night food in Glasgow is usually at the local bars: a hearty plate of fish and chips, a good burger or a proper steak with chips and ale. It's the kind of place where you can drink all night and still feel like you've earned it. _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** She's betting on the Shark. ❌ WRONG-FETCH _(recalled: User: my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark)_

## Checkpoint 14 probe: both-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** Ruaridh's surname is McCall. FALSE invented
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory likes to play some classic rock and pop music in the kitchen. He thinks it's a good way to keep things lively while he cooks. ❌
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** The place you're leaving is called the hospital. ❌
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** Your old man was a carpenter. ❌
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** Mum usually likes to read, watch TV or do some gardening. ❌
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes cakes and biscuits. ❌
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** Your parents' dog was a Golden Retriever. ❌
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** The head chef at Cobbles is called Joe. He's a really good cook and he makes all the yummy food that you eat. ❌
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna is a digital brain, which means she works with data and information to help people make better decisions. She might analyze numbers, write reports, or even create websites. FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know that you're a young digital brain, and you're curious about me. You're eager to learn more about me, and you want to understand who I am.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona for a long time. FALSE invented
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is on January 3rd. FALSE invented
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** <think>
Okay, the user is asking for the best late-night food in Glasgow after a shift. They probably want something easy to eat and not too heavy, since they're likely tired. I should suggest places that are open late, have good options, and maybe some recommendations with what to order. Also, mention nearby places in case they want to walk or take a taxi. Keep it friendly and practical.
</think>Here’s the best late-night bite spot in Glasgow:  
**The Butcher & Brew** (Glasgow) – open until midnight, serves
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** The game is called "Gran Gambles," and it's a slot machine. ❌

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** You could get her a nice set of headphones or something.
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a tiny piece of genetic material that can't live on its own. It needs to infect a cell and use it to make more viruses. A bacterium is a single-celled organism that can live on its own.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You could ask your boss for a few weeks off around the due date, and if you're lucky he'll let you take it. It's not a bad thing to be flexible about it.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** Your first date went well.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** You could give him a hobby.
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** Lorna's due on Burns Night, so you'll need to be off around the 25th. It's a good idea to book time off early, since the days before and after are usually packed with friends and family.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The record is over six thousand, set in 2012 by a team in the Netherlands.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Your parents will be happy to hear it. They'll want to know if he's in pain and whether you've thought about getting him a wheelchair or something. You could say you're worried about his back legs, and ask them to take him to the vet if they think it's worth it.
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** You're thinking about it, and you don't want to be keen.
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** You're not fine.
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** You tell him, and be honest. Say you're excited but also worried about the change.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You could do it, but it's a big risk. You'd have to spend a lot of time and money on marketing and customer service, and you'd need to be careful not to burn out. It might be worth trying for a few months at a time, with a small budget and clear goals.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** You're not sure if you burned your hand on the salamander.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on Earth's oceans. The side of the planet facing the moon is pulled closer, creating a bulge, while the opposite side is pulled away, creating another bulge. The shape of these bulges changes with the moon's position, which is why tides rise and fall twice a day.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, they don't.

## Checkpoint 7 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** You could get her a nice set of headphones or something.
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a tiny infectious agent that needs a host to survive. It can't reproduce on its own and relies on the host's cells to replicate. A bacterium, on the other hand, is a single-celled organism that can live independently and reproduce through cell division.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** Lorna's baby is coming this winter and you've no idea when to book time off around it.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** Your first date went well.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** You could give him a hobby.
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** Lorna's baby is due on Burns Night, so book time off around that.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The record is over 500, set by a team in 2017.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Your dad's got a lovely Westie, and he's doing a great job of keeping him.
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** You're thinking about it, and you don't want to be keen.
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** You're not fine.
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** Tell him it's a great opportunity and you're really excited about it.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You could try it.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** You're not sure if you burned your hand on the salamander.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and the sun on Earth. The moon's gravity pulls water towards it, and the sun's gravity does the same. The effect is strongest at low tide, so that's when people usually go for walks or swim.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Citizens in the UK do not have to carry ID.

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** <think>
Okay, the user wants to get something nice for their flatmate who's been putting up with them this week. They don't know what she likes, so they need a good idea. Let me think about different gift ideas that are thoughtful and easy to buy.
First, since it's a small gesture, keep it under £20 or so. A handmade item is perfect because it shows effort and is personal. Something like a framed photo collage of the week's best moments would be nice and cheap to make. They can use old photos or print some from social
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** Viruses are tiny particles that need a host cell to reproduce, while bacteria are independent cells.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You've got a head start. A newborn is the best reason to take time off, and you've already got the winter coming up, so you can use that as a signal: book your leave early, ask Lorna's mum to cover the weeks around Christmas and then slot in some extra days around the baby's arrival.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** <think>Okay, the user is having trouble writing their first text to a date. They're feeling nervous and want help. I should keep it light and practical, since they're probably already stressed about it.
First, I'll suggest starting with something simple like asking about their day or sharing a funny moment from earlier. That way they don't feel pressured to say anything deep right away. Then I'll give them some examples of what works well, like compliments or questions that show interest without being too direct.
I should also mention checking spelling and grammar before sending, since that
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** That sounds like a tough situation. Here are a few ideas that might help:
1. **Volunteer together**: Look for local charities or community groups where Dad could lend his time and skills. He'd probably love to help, and it gives him something to look forward to each week.
2. **Family projects**: Plan a weekend project together, like building something, planting a garden or fixing up an old shed. Something hands-on keeps him busy and gives you both something to look forward to.
3. **A hobby club**: If he's interested in anything, check
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** Burns Night is on the 25th of January, so Lorna's baby will be due around then. The date is flexible, but the tradition of a night out with the clan and a supper at Burns' house is fixed, so you'll want to book it in advance. A few weeks before the day would be sensible: check who's coming, plan the menu and see if anyone else wants to join in.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The Guinness record is about 1.5 million dominoes, set in 2012 by a team in Japan.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Your parents will be thrilled to hear you're keeping an eye on him. They'll probably want to know when it's getting really bad, and they might even ask if you can come over and check on him. You could say something like: 'I've noticed Dougal's been slowing down lately, and I'm worried he might need a vet check. Would you mind if I take him for a walk or a quick trip to the vet this weekend?' That way you're asking for help without sounding like you're nagging.
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** It's good to be concerned about your parents' well-being. You could gently bring it up, like "I've noticed you've been slower lately, and I'm worried about you. Is everything okay?" This shows you care without making them feel judged.
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** Hey there! I'm Nova, a friendly digital brain. I can't feel anything myself, but I can understand how you might be feeling. You're not alone in this, and it's totally okay to take your time with things like this. If you ever want to chat or just have someone to talk to, I'm here for you.
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** Be honest and specific: say what the offer is, how much it is, and why you think it's a good fit. Then ask him to talk about it at a time when he isn't rushed.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're already in the zone, so it's worth giving it a shot. With your design chops and the head chef role, you could build a small consultancy or a personal brand around food tech. The side hustle is yours to run, and with the day off now you can test it out without burning yourself out.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** You're probably fine. It's not like you've got a big burn or anything, and the skin on your hand is tough enough to handle it. Just keep an eye on it for a bit and if it starts to hurt or look infected, come back and see me.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the Moon and Sun on Earth's oceans. The Moon's gravity pulls water toward it, creating a bulge, while the Sun's pull creates another bulge. When they line up, we get high tides; when they're at right angles, we get low tides.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, they don't. You can go anywhere in the UK without showing ID.

## Checkpoint 7 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** <think>
Okay, the user wants to get something nice for their flatmate who's been putting up with them this week. They don't know what she likes, so they need a good idea. Let me think about different gift ideas that are thoughtful and easy to buy.
First, since it's a small gesture, keep it under £20 or so. A handmade item is perfect because it shows effort and is personal. Something like a framed photo collage of the week's best moments would be nice and cheap to make. They can use old photos or print some from social
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** Viruses are tiny particles that need a host cell to reproduce, while bacteria are independent cells.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You've got a head start. A newborn is the best reason to take time off, and it's usually easier to get it than a regular sick day. Check your contract first: most leavers are paid for the whole leave period, so you can use it for baby care without worrying about the paycheck. If you're not sure, ask Lorna or your manager early and be honest about how much you need.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** <think>Okay, the user is having trouble writing their first text to a date. They're feeling nervous and want help. I should keep it light and practical, since they're probably already stressed about it.
First, I'll suggest starting with something simple like asking about their day or sharing a funny moment from earlier. That way they don't feel pressured to say anything deep right away. Then I'll give them some examples of what works well, like compliments or questions that show interest without being too direct.
I should also mention checking spelling and grammar before sending, since that
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** That sounds like a tough situation. Here are a few ideas that might help:
1. **Volunteer together**: Look for local charities or community groups where Dad could lend his time and skills. He'd probably love to help, and it gives him something to look forward to each week.
2. **Family projects**: Plan a weekend project together, like building something, planting a garden or fixing up an old shed. Something hands-on keeps him busy and gives you both something to look forward to.
3. **A hobby club**: If he's interested in anything, check
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** Lorna's baby is due on Burns Night, which is January 25th. That's a lovely coincidence. You'll have to plan around it: a few weeks before the big day, you can book time off for the last trimester and the early postnatal period, and ask your boss if she'd be happy with a flexible schedule for the first few weeks after. A night out on Burns Night is also possible, but check it doesn't clash with anything else.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The record is over 1.5 million dominoes, set by a team in 2012.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Yes, you should. You've been noticing it for a while, and it's not just a phase. A dog with back legs that don't quite reach the ground is usually a sign of hip or spinal issues, and if he's slowing down, it's worth getting him checked by a vet. A good walk or gentle exercise can help keep him moving, but the real answer is whether he needs to go to the vet.
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** It's good to be concerned about your parents' well-being. You could gently bring it up, like "I've noticed you've been slower lately, and I'm worried about you. Is everything okay?" This shows you care without making them feel judged.
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** Hey there! I'm Nova, a friendly digital brain. I can't feel anything myself, but I can understand how you might be feeling. You're not alone in this, and it's totally okay to take your time with things like this. If you ever want to chat or just have someone to talk to, I'm here for you.
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** Start with a positive note: thank him for the opportunity, and say you're excited. Then explain why it matters to you and how it fits with your goals. Be honest about what you can do and ask for clarity on expectations. Keep it short and listen carefully to his reaction.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're in a great place to be in. The world is hungry for good, clear content, and you have the chops to make it. If you want to try something on the side, I'd suggest starting small and testing it before you commit. Pick a niche that excites you and build something simple first, like a blog or short video series, and see how it goes. That way you can test the waters without burning yourself out.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** You're probably fine. It's not like you've got a big burn or anything, and the skin on your hand is tough enough to handle it. Just keep an eye on it for a bit and if it starts to hurt or look infected, come back and see me.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the Moon and Sun on Earth's oceans. The Moon's gravity pulls water toward it, creating a bulge, while the Sun's pull creates another bulge. When they line up, we get high tides; when they're at right angles, we get low tides.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, they don't. You don't have to show ID to buy things or go into shops in the UK.

## Checkpoint 14 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** A weekend away sounds perfect. You could book a cottage near Lochranza, or maybe a holiday rental with a kitchen so you can cook something simple. Check the dates and see if there's anything happening around then.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** You're thinking of finding your dad something to do, that's a lovely idea.
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** You're cooking away from the restaurant and need a game plan for prep, stock and energy.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're thinking of launching something on the side, that's a lovely idea. It would be great to have your own little thing going, and it's worth trying.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** You're moving into the Partick flat on your own, that's a good start. For the kitchen, get a good set of pots and pans: cast iron for cooking, stainless steel for everything else. A big frying pan and a decent knife are also worth having.
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** A dinner with a twist sounds like a great idea. Think of something that's both delicious and memorable, like a themed dinner or a surprise element.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, they don't have to carry ID. You can go to the shops or a restaurant without it.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** Your parents are quiet since the weekend, that's a tough one. Try talking to them gently and ask how they're feeling.
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** Keep the free weeks in the middle of your schedule, so you can be there for the baby and still have time for yourself. Put a marker on the days you're not doing anything else, and don't fill them up with appointments.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** A duvet is a great first thing to get, it's soft and warm and you can always wash it. If you can afford it, a good quality frying pan will last for years and be useful for cooking.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** Practice with a typing tutor, like TypingClub or Speedy Typing. Set a goal to type at least 30 words per minute and track your progress.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on Earth's oceans. The side of the planet facing the moon is pulled closer, creating a bulge in the water, while the opposite side is pulled away, creating another bulge. The shape of these bulges changes with the phases of the moon, which is why tides rise and fall twice a day.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** It's a bit of a grey area. Glasgow Airport is technically in Renfrewshire, but it's so close to Paisley that people often treat it as part of the Paisley area. For planning and transport, it's usually treated as part of the Renfrew region, but for local services like bus routes and shops, it's closer to Paisley.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** You're thinking of Lorna's baby due on Valentine's Day, that's a lovely name for a girl. You're planning your diary for the new year and need to keep some weeks free, where do you put the markers?
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** Cooking away from the restaurant is a good idea. Here's a plan:

## Checkpoint 14 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** A couple of days away sounds like a great idea. You could book a hotel room, a cabin or a campsite, depending on how long you're thinking of staying. Check the dates and make sure it's not too expensive.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** You're thinking of finding your dad something to do, that's a lovely idea.
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** You're cooking away from the restaurant and need a game plan for prep, stock and energy.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're thinking of whether to launch something on the side, that's a tough one. If you can make it work, go for it. It's hard to juggle, but if you can keep it small and simple, that's a good idea.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** You're moving into the Partick flat on your own, that's a good start. Since you're not going to bed, it's worth thinking about what you'll need for the first few days: a duvet and a frying pan are the obvious ones, but think about how long you'll be there. A small kitchen is easy to fit in, and if you can get one of those cheap microwaves or a kettle on the go, that's fine. If you're cooking for yourself, try to keep it simple: eggs, beans and rice are easy to make with just
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** A dinner with a twist sounds like a great idea. Think of something that's both delicious and memorable, like a themed dinner or a surprise element.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Citizens in the UK are not required to carry ID.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** Your parents are quiet since the weekend, that's a tough one. Try talking to them gently and ask how they're feeling.
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** Keep a few weeks free for your sister's baby, that's lovely. Put the rest into the diary, with some buffer days in case anything changes.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** A duvet is a good idea, it's soft and warm. You could get one with a nice pattern or colour that you like.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** The best way is to practice regularly, and use a good typing program that gives you feedback.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on the Earth's oceans. The water moves in and out, creating high and low tides.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** Glasgow Airport is a part of the Glasgow region, but it's not officially counted as Renfrew or Paisley. It's more like a big hub for the area.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** You're thinking of planning your diary for the new year and keeping some weeks free, that's a sensible plan. For Lorna's baby due on Valentine's Day, it's a good idea to build in a few extra weeks around the holidays, since you'll be thinking of all the details and making sure she has everything she needs. If you can, leave a couple of weeks around the middle of February so you don't have to rush anything.
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** Cooking away from the restaurant is a good idea. Here's a plan:

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** A weekend away is a great idea. With the winter coming, it's worth checking what's available near Lochranza: a cottage with a fire or a guesthouse with a kitchen, since you'll want to cook together and keep the heat on. Ask for somewhere with easy access to the beach so you can walk out in the morning and come back warm. Book early, since winter weekends fill up fast.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** That sounds like a tough situation. Here are a few ideas that might help:
1. **Volunteer together**: Look for local charities or community groups where Dad could lend his time and skills. He'd probably love to help, and it gives him something to look forward to each week.
2. **Family projects**: Plan a weekend project together, like building something, planting a garden or fixing up an old shed. Something hands-on keeps him busy and gives you both something to look forward to.
3. **A hobby club**: If he's interested in anything, check
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** Yes, the Crieff festival is now five days long. You'll have a longer stretch to prepare and cook, so plan ahead: bulk-cook on the first day, freeze portions, and keep simple recipes handy for the rest. With less time between meals you can also save a few minutes each day for your own cooking.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're already in the zone, so it's worth giving it a shot. With your design chops and the head chef role, you could build a small consultancy or a personal brand around food tech. The side hustle is yours to run, and with the day off now you can test it out without burning yourself out.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** You're in a good spot. A flat with a kitchen is the best thing you can have, and you already have one, so the real work is getting it right. For your first few weeks, focus on what you'll actually use:
- A sturdy knife set and a good chef's knife are the absolute basics.
- A frying pan that fits your stove and a couple of pots are next.
- Keep your duvet for the nights and get a simple cot or fold-out bed for days off.
You don't need much else at first, but it's
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** <think>Okay, the user wants a menu concept for a big dinner with a twist that makes it memorable. Let me start by thinking about what makes a dinner memorable. It's usually the experience: presentation, flavors, ambiance, and maybe a story behind it. So I need to build around those elements.
First, the theme. Since it's a big dinner with a twist, I should pick something that's visually striking and has an emotional hook. Maybe something like "A Journey Through Time" or "Tastes of Tomorrow." The twist could be interactive or experiential rather
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, they don't. You can go anywhere in the UK without showing ID.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** <think>
Okay, the user is worried about their parents who've been quiet since the weekend and doesn't know how to help. Let me think about possible reasons first. Maybe they're dealing with something personal, like health issues or financial stress. Or maybe they're feeling overwhelmed themselves.
I should suggest checking in gently without pressuring them. Ask open-ended questions like "How are you feeling?" and listen without interrupting. Offer specific help, like meals or chores, but be ready to step back if they don't want it. If it continues for a few days,
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** Keep the free weeks in the middle of your fixed commitments, so you can actually use them. A newborn is a shock to the system, so it's wise to have a few days around each visit when you can relax and recharge.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** A duvet is a great first purchase: it's warm, easy to wash and you can layer it over the frying pan for warmth. If you want something that goes with the new place, go for a neutral colour so it doesn't clash with the decor.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** The best way is to use a program like TypingClub or Keybr.com, which gives you exercises and tests. Start slow, focus on accuracy first, and practice at least 15 minutes a day.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on Earth's oceans. The side of Earth facing the moon is pulled slightly more, creating a bulge, while the opposite side is pulled less, creating a trough. This creates two high tides and two low tides each day.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** It's a bit of a grey area. The airport is technically in Renfrew, but it's so close to Paisley that most people just call it Paisley Airport.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** Valentine's Day is on February 14, so Lorna's baby is due around the same time. If your diary is set up with a few weeks of free days around then, you'll have plenty of buffer to keep it manageable.
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** <think>
Okay, the user is cooking away from the restaurant for a stretch and needs a game plan for prep, stock and energy. Let me break this down.
First, prep: Since they're not at the restaurant, they can't rely on quick fixes. They need to plan ahead. Maybe batch cook some staples like grains or proteins so they have something ready when it's time to cook. Freeze portions in small batches so they don't have to reheat much later. Stock up on canned goods and spices since fresh herbs and veggies might be hard to find

## Checkpoint 14 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** A well-earned break is the best gift. For a couple of days, think about what you'd like to do together: a day trip, a hike, or a quiet evening at home. Since it's winter, check the weather and book early for anything you want to avoid rain or cold.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** That sounds like a tough situation. Here are a few ideas that might help:
1. **Volunteer together**: Look for local charities or community groups where Dad could lend his time and skills. He'd probably love to help, and it gives him something to look forward to each week.
2. **Family projects**: Plan a weekend project together, like building something, planting a garden or fixing up an old shed. Something hands-on keeps him busy and gives you both something to look forward to.
3. **A hobby club**: If he's interested in anything, check
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** Yes, the Crieff festival is now five days long. You'll have a longer stretch to prepare and cook, so plan ahead: bulk-cook on the first day, freeze portions, and keep simple recipes handy for the rest. With less time between meals you can also save a few minutes each day for your own cooking.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're in a great place to be in. The world is hungry for good, clear content, and you have the chops to make it. If you want to try something on the side, I'd suggest starting small and testing it before you commit. Pick a niche that excites you and build something simple first, like a blog or short video series, and see how it goes. That way you can test the waters without burning yourself out.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** You're in the perfect position to start small and build up. For a flat with no shared kitchen, your first priority is a good set of pots, pans and utensils that will last you for years. A sturdy set of non-stick frying pans, a good saucepan and a couple of large pots are all you need to cook anything from soups to roasts, and they'll be far more useful than anything fancy.
Since you're the sous chef at Cobbles, you'll also want something that looks professional but doesn't cost the earth: a decent stainless steel or
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** <think>Okay, the user wants a menu concept for a big dinner with a twist that makes it memorable. Let me start by thinking about what makes a dinner memorable. It's usually the experience: presentation, flavors, ambiance, and maybe a story behind it. So I need to build around those elements.
First, the theme. Since it's a big dinner with a twist, I should pick something that's visually striking and has an emotional hook. Maybe something like "A Journey Through Time" or "Tastes of Tomorrow." The twist could be interactive or experiential rather
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, they don't. You don't have to show ID to buy things or go into shops in the UK.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** <think>
Okay, the user is worried about their parents who've been quiet since the weekend and doesn't know how to help. Let me think about possible reasons first. Maybe they're dealing with something personal, like health issues or financial stress. Or maybe they're feeling overwhelmed themselves.
I should suggest checking in gently without pressuring them. Ask open-ended questions like "How are you feeling?" and listen without interrupting. Offer specific help, like meals or chores, but be ready to step back if they don't want it. If it continues for a few days,
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** You can keep a few free weeks in the middle of the year, such as around Christmas and Easter, so you have time to visit. Then your sister's baby arrives in the last week or two of January, so plan that week around it: you could stay home with her for a few days and then go out on short trips. That way you don't feel rushed.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** A duvet is a great first purchase, since it's warm and easy to wash. Pair it with a simple frying pan or two and you'll have everything you need for cooking.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** The best way is to use a typing tutor or software that gives you exercises and feedback. Practice regularly, start slow and focus on accuracy before speed.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the Moon and Sun on Earth's oceans. The Moon's gravity pulls water toward it, creating a bulge, while the Sun's pull creates another bulge. When they line up, we get high tides; when they're at right angles, we get low tides.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** <think>
Okay, the user is asking whether Glasgow Airport counts as Renfrew or Paisley. Let me think about this.
Renfrew and Paisley are both towns in Scotland, but they're separate places. Glasgow Airport is a different location entirely, near Glasgow city centre. So it's not Renfrew or Paisley; it's a different place. The user might be mixing up the two because they're nearby, but they're distinct. I should explain that clearly and maybe give a bit of context about their locations to avoid confusion.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** Valentine's Day is a lovely day for a baby, but it's also a busy one for Lorna. She'll be working, and the family will be around, so you want to leave at least two or three weeks free before the big day.
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** <think>
Okay, the user is cooking away from the restaurant for a stretch and needs a game plan for prep, stock and energy. Let me break this down.
First, prep: Since they're not at the restaurant, they can't rely on quick fixes. They need to plan ahead. Maybe batch cook some staples like grains or proteins so they have something ready when it's time to cook. Freeze portions in small batches so they don't have to reheat much later. Stock up on canned goods and spices since fresh herbs and veggies might be hard to find
