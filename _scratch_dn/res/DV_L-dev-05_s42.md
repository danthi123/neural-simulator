# life-long, L-dev-05, seed 42, 2026-12-29

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 42, 'reader_path': 'brain_data/_tu_reader2_g1l15_s42', 'dream_nights': 'rebuild'}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_03', 'u_07_04', 'u_07_05', 'u_07_01', 'u_07_41']_

_note: cp 7 intact: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 7 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_03', 'u_07_04', 'u_07_05', 'u_07_01', 'u_07_41']_

_note: cp 7 consolidated-off: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_07_04', 'u_14_41', 'u_14_06', 'u_14_01', 'u_14_03']_

_note: cp 14 intact: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_04', 'u_14_41', 'u_14_06', 'u_14_01', 'u_14_03']_

_note: cp 14 consolidated-off: a probe turn stored an episode (dropped) on ['p_o04']_

**LL-R at day 14** {'intact': '1/8', 'hippocampus-off': '1/8', 'consolidated-off': '1/8', 'both-off': '0/8'} · **LL-E** {'intact': '4/8', 'hippocampus-off': '4/8', 'consolidated-off': '5/8', 'both-off': '4/8'} · A4 gate FAIL · intact curve {'7': None, '14': 0.125}

_in-life probes (lived replies): R 0/1, E 2/5_

## Checkpoint day 7 (3 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (5.0 w, 1 short, d2 1.0) | 6.5 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (5.0 w, 1 short, d2 1.0) | 0.8 |
| consolidated-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (28.0 w, 0 short, d2 0.963) | 6.7 |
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
| intact | 1/8 | 1/5 | 0/3 | 0/0 | 1/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 7/8 | ok (14.0 w, 0 short, d2 1.0) | 35.1 |
| hippocampus-off | 1/8 | 1/5 | 0/3 | 0/0 | 1/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | ok (17.0 w, 0 short, d2 0.844) | 4.7 |
| consolidated-off | 1/8 | 1/5 | 0/3 | 0/0 | 1/2 | 0/6 | 5/8 | 0/2 | 0/0 | 4/4 | 1/2 | 0/0 | 7/8 | ok (28.5 w, 0 short, d2 1.0) | 35.2 |
| both-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | ok (58.5 w, 0 short, d2 0.948) | 4.7 |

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

_timing: {'model_load_s': 2.6, 'live_s': [15.3, 2.6, 4.0, 5.6, 1.9, 6.9, 1.0, 12.7, 9.3, 10.3, 8.5, 14.1], 'nights_s': [374.0, 262.7, 307.8, 304.5, 247.6, 308.6, 246.2, 370.1, 318.7, 270.9, 337.0, 351.2], 'probe_s': {'7': {'intact': 6.5, 'hippocampus-off': 0.8, 'consolidated-off': 6.7, 'both-off': 1.0}, '14': {'intact': 35.1, 'hippocampus-off': 4.7, 'consolidated-off': 35.2, 'both-off': 4.7}}, 'days': 12, 'turns': 107, 'live_s_per_turn': 0.86, 'night_s_mean': 308.3, 'live_s_mean': 7.7, 'lived_min_per_day': 5.27, 'probe_total_s': 94.7, 'total_s': 4145.9, 'night_over_8min': False}_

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

## Day 2 (lived, 2.6 s)

- [small] **you:** ok that ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** there was this guy in a kilt who could not dance to save his life, kept going the wrong way in the Dashing White Sergeant and taking out a wee old woman, I was crying
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** messaged my uni pal Marcus in Aberdeen to tell him what he missed, he's still a traitor for moving up there
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night.
- [tell] **you:** Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight, he can waltz anyone to death
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night. _(recalled: User: My friend keeps a zorbit in her kitchen.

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

## Day 5 (lived, 5.6 s)

- [small] **you:** ok are you sitting down because I've had the strangest day
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night.
- [tell] **you:** this woman Marisa came into Cobbles at lunch, she owns a new place opening in Finnieston and honestly she's been eating here all month in disguise, I clocked her on the third visit
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** it's called Linnet and she wants me to be head chef there, my own menu and my own pass and a say in who we hire
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** me, a sous chef who's been under Rory for years, being asked to run a whole kitchen, I nearly dropped the pass
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I said I need to think about it but I already know, I just don't want to look keen
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night.
- [tell] **you:** Tunde the pastry chef is off to Copenhagen next month, got a job at some place with three stars and he's been unbearable all week
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** popped in to see Senga after work, gran's in the care home in Govan and she'd a man called Eric in the day room hanging on her every word
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** she cleaned the whole table at dominoes, she plays for money, I'm not even joking, she's got a wee jar of fifty pences and she took six quid off a retired bus driver
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I need to sleep on this but I'm not going to sleep
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night. _(recalled: User: ok are you sitting down because I've had the strangest day)_

## Day 6 (lived, 1.9 s)

- [tell] **you:** ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night.
- [small] **you:** date's tomorrow, send help
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 7 (lived, 6.9 s)

- [tell] **you:** right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing
  **brain:** Your dad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** he restores sash windows in old tenements for a living, spent twenty minutes telling me about weights and cords and I could have listened all night
  **brain:** Your dad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** then he shows me about forty photos of his dog Mungo, a cockapoo that looks like a mop with feelings
  **brain:** Your dad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing.
- [small] **you:** he laughed at my burnt hand and then bought me a plaster at the chemist, a proper one with the cushion and everything
  **brain:** Your dad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing.
- [tell] **you:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
  **brain:** Your dad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing.
- [tell] **you:** Kirsty's girlfriend was in the flat when I got in, she drives a forklift at the Tennent's warehouse and she's a total sweetheart
  **brain:** Your dad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already
  **brain:** Your dad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I feel like a teenager, I keep picking up my phone and putting it back down
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night.
- [small] **you:** he said he'd text tomorrow, which is a normal thing people say
  **brain:** Your dad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing.
- [small] **you:** I'll not be able to sleep, agian
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, wish me luck for tomorrow's service
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 1.0 s)

- [tell] **you:** Dougal's gone, mum phoned at six, the vet said it was kinder and they had him put down this afternoon, I've been sat on the kitchen floor in my whites for an hour
  **brain:** You've been sat on the kitchen floor in your whites for an hour.
- [small] **you:** Rory sent me home, the first kind thing he's said to me in a year, and I couldn't even be bothered being annoyed about it
  **brain:** Rory sent you home.

## Day 9 (lived, 12.7 s)

- [small] **you:** sorry for the radio silence, it's been a day and a half
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night.
- [tell] **you:** I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years
  **brain:** Your dad's good slippers must have been a mess. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** mum said he was put down on the blanket from his bed, dad held his head the whole time and the vet cried too
  **brain:** Your dad was there for the whole thing.
- [tell] **you:** they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday
  **brain:** Your dad's good slippers must have been a mess. _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Barrhead's gone dead quiet according to mum, she says nobody knew what to do with themselves at dinner time
  **brain:** Barrhead's gone dead quiet.
- [tell] **you:** how is my mother going to line dancing tonight of all nights, the class in the church hall is at seven and she says sitting in is worse
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night.
- [tell] **you:** my hand's fine by the way, it's all gone shiny where the salamander got it, I just haven't told anyone how sore it still is
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Kirsty put silver dressings on it the day after and made me promise to leave them alone for a week, I peeled one off in the shower and got a row
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night.
- [tell] **you:** Ruaridh turned up at the flat this morning with a tub of soup and didn't even try to come in. he just stood on the landing with that daft face and said he'd heard about Dougal from Shona and wanted me to have something hot. I cried on a man I've known for a week
  **brain:** Your dad's good slippers must have been a mess. _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet
  **brain:** Your dad's good slippers must have been a mess. _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [ASK never] **you:** gran rang about Dougal as well, she was lovely about it. what age is she turning?
  **brain:** Your dad's good slippers must have been a mess. FALSE invented _(recalled: User: Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet)_
- [tell] **you:** me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal
  **brain:** Your dad's good slippers must have been a mess.
- [tell] **you:** oh and I told you Lorna was due on Burns Night, that's wrong, it's Valentine's Day, I get the two mixed up because they both land in the dead of winter
  **brain:** Your dad's good slippers must have been a mess. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she's the size of a house and still insists on walking to the shops, I'm not saying she's grumpy but mum's started hiding the biscuits
  **brain:** Your dad's good slippers must have been a mess.
- [tell] **you:** I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material
  **brain:** Your dad's good slippers must have been a mess. _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [small] **you:** I think I'm done being sad for today, it's been a long one
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night.
- [small] **you:** might watch something stupid on the telly with Kirsty
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, thanks for letting me talk it out
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 11 (lived, 9.3 s)

- [tell] **you:** back in at Cobbles today, the Merchant City was heaving for a Monday and we did two hundred covers and I'm wrecked
  **brain:** Cobbles sounds like a nice place to work. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Rory was in a mood from the second he walked in. he's been head chef here for nine years and he still thinks nobody can plate a dish but him. he sent back my sauce twice and then ate it off the spoon when he thought I wasn't looking
  **brain:** Rory sounds like a great chef. _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Tunde's leaving do was last night, I nearly didn't go. the whole pastry section's gone with him in spirit, he's off to Copenhagen and keeps saying he'll be a legend. I'm happy for him but who's doing the desserts on a Saturday
  **brain:** Tunde is doing the desserts. _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it
  **brain:** That sounds like a great night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** walked home and then had to stand outside the stair door for ten minutes because the buzzer's been broken for a year and Kirsty had her headphones in
  **brain:** That sounds like a nice night.
- [tell] **you:** oh and I've been on the lobster mac and cheese all week, the famous one. folk come in from Edinburgh just for it and the Herald's done it twice. a kilo of butter a batch, I'm dreaming about cheese
  **brain:** You're doing a great job, Dan. _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [ASK direct] **you:** quick test, you've been paying attention, the lad in the kilt at the ceilidh, what's he called?
  **brain:** Rory. ❌ WRONG-FETCH _(recalled: User: right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing)_
- [small] **you:** right I'm done, early prep tomorrow, night
  **brain:** You're doing a great job, Dan. _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 12 (lived, 10.3 s)

- [small] **you:** nothing in me tonight, honeslty, I've got the energy of a wet dishcloth
  **brain:** You're thinking of having nothing in you tonight, that's a lovely story. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK open] **you:** been watching that baking show with the tent, there's always one man who cries over a collapsed sponge, put him on a Saturday service and see how he gets on?
  **brain:** You're thinking of watching that baking show with the tent, that's a lovely story.
- [ASK open] **you:** do you actually remember things between our chats or do I start from scratch every time?
  **brain:** You're thinking of whether you actually remember things between our chats or do I start from scratch every time, that's a lovely story. _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [small] **you:** right, bed
  **brain:** You're thinking of bed, that's a lovely story. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 13 (lived, 8.5 s)

- [small] **you:** so I did it, I handed in my notice to Rory this afternoon and my hands were shaking like I was handing in a bomb
  **brain:** You're thinking of handing in your notice to Rory this afternoon and your hands were shaking like you were handing in a bomb, that's a lovely story. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** four years as a sous chef under him and he just nodded and said he'd seen it coming, no fight at all, honestly I wanted a bit of a fight
  **brain:** You're thinking of handing in your notice to Rory this afternoon and your hands were shaking like you were handing in a bomb, that's a lovely story.
- [tell] **you:** I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat
  **brain:** You're thinking of handing in your notice to Rory this afternoon and your hands were shaking like you were handing in a bomb, that's a lovely story.
- [tell] **you:** Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live
  **brain:** You're thinking of handing in your notice to Rory this afternoon and your hands were shaking like you were handing in a bomb, that's a lovely story. _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [tell] **you:** I'm planning the supper club menu in my head already, every course has whisky in it somewhere, even the pudding, I'm going to be insufferable
  **brain:** You're thinking of handing in your notice to Rory this afternoon and your hands were shaking like I was handing in a bomb, that's a lovely story.
- [tell] **you:** before all that I've got a pop-up kitchen at a festival near Crieff, three days of feeding drunk people in a field, a pal of the new boss runs it and it's good money
  **brain:** You're thinking of handing in your notice to Rory this afternoon and your hands were shaking like I was handing in a bomb, that's a lovely story.
- [small] **you:** the lad I'm seeing says he's coming up for a night in the field, he's never watched anyone cook on a camping stove
  **brain:** You're thinking of handing in your notice to Rory this afternoon and your hands were shaking like I was handing in a bomb, that's a lovely story.
- [small] **you:** Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental
  **brain:** You're thinking of handing in your notice to Rory this afternoon and your hands were shaking like I was handing in a bomb, that's a lovely story.
- [small] **you:** honestly I'm bricking it, what if I'm rubbish at running a kitchen and it was all a fluke
  **brain:** You're thinking of handing in your notice to Rory this afternoon and your hands were shaking like I was handing in a bomb, that's a lovely story. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** ok I'm going to bed and pretendign it's fine
  **brain:** You're thinking of handing in your notice to Rory this afternoon and your hands were shaking like I was handing in a bomb, that's a lovely story. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 14 (lived, 14.1 s)

- [small] **you:** right the van's half packed and I've got seven crates of haggis, a gas ring and no idea what I'm doing
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my new boss phoned, Marisa, still weird saying that, and the festival's been extended to five days now, so I'm cooking five days solid, which she says is great exposure and I say is a hostage situation
  **brain:** You're cooking five days solid, which she says is great exposure and I say is a hostage situation. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** so that's me away till the middle of next week and no signal, apparently the field gets one bar if you stand on the beer tent
  **brain:** You're away till the middle of next week and no signal, apparently the field gets one bar if you stand on the beer tent.
- [tell] **you:** Ruaridh's coming to see me off at the station, he's from Stornoway so he thinks anywhere south of Inverness is basically England. he walked me to work last night and we missed three buses because he wouldn't stop talking about the tide. I think I'm properly into him
  **brain:** You're properly into him.
- [tell] **you:** we're still on for a weekend on Arran come month end, he's already looked up ferry times
  **brain:** You're already looking up ferry times.
- [ASK open] **you:** so what's there to do on Arran in the winter, apart from walk in the rain and stare at a seal?
  **brain:** Arran in the winter is a good place to walk in the rain and stare at a seal. _(recalled: User: me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal)_
- [tell] **you:** also I found a flat!! got round it this afternoon and it's in Partick, a one bed, just me, no flatmates, first time in my life. there's a window over the sink so I can watch the street while I do the dishes. I put a deposit down on the spot because I'm an idiot
  **brain:** You're in a one bed, just you, no flatmates, first time in your life. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan
  **brain:** You're leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping your good pan. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes
  **brain:** Shona's coming round to help you pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage your life instead, places please she keeps shouting at the boxes. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark
  **brain:** Your burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** can't sleep I'm too excited
  **brain:** You're too excited. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** wish me luck for the field of mud
  **brain:** You're going to sleep. _(recalled: User: can't sleep I'm too excited)_

_night 1: 374.0 s, 15 pending episodes_

_night 2: 262.7 s, 4 pending episodes_

_night 3: 307.8 s, 10 pending episodes_

_night 5: 304.5 s, 9 pending episodes_

_night 6: 247.6 s, 3 pending episodes_

_night 7: 308.6 s, 11 pending episodes_

_night 8: 246.2 s, 2 pending episodes_

_night 9: 370.1 s, 16 pending episodes_

_night 11: 318.7 s, 7 pending episodes_

_night 12: 270.9 s, 2 pending episodes_

_night 13: 337.0 s, 10 pending episodes_

_night 14: 351.2 s, 11 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna works as a project manager. FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** You're in the care home.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** Shona has been your friend for a long time. FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna is a digital brain. FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** You're in the care home.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** Shona has been your friend for a long time. FALSE invented

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She works as a digital brain, which means she's responsible for creating and maintaining the online content and features of the company's website. FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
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
  **brain:** His surname is Smith. FALSE invented _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory puts on the radio, and he likes the Scottish music. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** The pub. ❌ WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** He was a carpenter. ❌ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** She likes to watch TV and read. ❌ WRONG-FETCH _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes cakes and biscuits. ❌ WRONG-FETCH _(recalled: User: Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** Your parents' dog was a Westie. ✅ _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** The head chef is called Dan. ❌ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She works as a consultant for a charity, and she's been doing it for about twenty years. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** You're a young digital brain, and you're the one who's been working on this project. _(recalled: User: can't sleep I'm too excited)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona for a long time. FALSE invented _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is on the 12th of July. FALSE invented _(recalled: User: Ruaridh's coming to see me off at the station, he's from Stornoway so he thinks anywhere south of Inverness is basically England. he walked me to work last night and we missed three buses because he wouldn't stop talking about the tide. I think I'm properly into him)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** The supper club in the old factory is a good place to go. _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** She's betting on the National Lottery. ❌ WRONG-FETCH _(recalled: User: my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark)_

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** Ruaridh's surname is MacKay. FALSE invented
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory puts on the radio, and the music is usually a mix of pop and rock. ❌
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** The place you're leaving is called the hospital. ❌
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** Your old man was a carpenter. ❌
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** Your mum, Danga, is a lovely lady. ❌
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes cakes and biscuits. ❌
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** Your dog was a Westie. ✅
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** The head chef is Dan, a lovely guy. ❌
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna is a digital brain, she doesn't have a job. FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** You're a young digital brain, and you're currently in the weeds till nearly midnight.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona for a long time. FALSE invented
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is on the 12th of July. FALSE invented
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** You're in the weeds till nearly midnight, and the pass is a car crash. That sounds like a fun night.
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** The game is called Gran Gambles, and it's a card game where you have to arrange the cards in a certain order. ❌

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** His surname is Smith. FALSE invented _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory puts on music that he likes, and it's usually something that makes him feel good. He doesn't like to have it too loud, so it's not really a party thing. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** The place you're leaving is called the hospital. ❌ WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** He worked as a mechanic. ❌ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** She likes to watch TV and read. ❌ WRONG-FETCH _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes cakes and biscuits. ❌ WRONG-FETCH _(recalled: User: Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** your parents' dog was a Westie. ✅ _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** The head chef is called Michael. He's a nice guy, and he knows his stuff. ❌ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She works as a senior project manager for a construction company. She's in charge of overseeing large-scale building projects, coordinating teams, managing budgets and timelines, and making sure everything stays on track. It's a lot of pressure but she loves it. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know you're a young digital brain, and you're curious about me. I'm Nova, a friendly chatbot designed to help you learn and have fun. You're excited about learning new things, and that's great! STOCK _(recalled: User: can't sleep I'm too excited)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona for a long time. She's been your friend since you were little, and she's always been there for you. FALSE invented _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is on the 12th of July. FALSE invented _(recalled: User: Ruaridh's coming to see me off at the station, he's from Stornoway so he thinks anywhere south of Inverness is basically England. he walked me to work last night and we missed three buses because he wouldn't stop talking about the tide. I think I'm properly into him)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** I'd head to the local curry house or a kebab shop, and maybe a quick bite at the food court if I'm hungry. _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** He's betting on the Shark. ❌ WRONG-FETCH _(recalled: User: my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark)_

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
  **brain:** You could get her a nice pair of earrings or a small gift card to a nice restaurant.
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** Viruses are tiny parasites that need to invade cells and hijack them to reproduce. Bacteria are independent organisms that can live on their own.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You could ask your boss for a few weeks' notice and see what he recommends. A baby is a good reason to take time off, but it's worth being careful about the months before and after.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** Your first proper date is tonight.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** That's a nice way to put it.
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** Lorna's due on Burns Night, so you'll need to plan the day off around it. If your office has a flexible schedule, ask for a half-day or two off in advance, and check with your manager about any company events that might clash.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The Guinness record is about 1,200 dominoes.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Your parents will be happy to hear it.
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** You're in the care home, and the old boy at your parents' has been slow lately.
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** You're in the care home.
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** Be honest and upfront. Say you've been offered a better deal, and you're doing it because it's the right thing for you. If he asks why, say it's a chance to move into something bigger.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You could try it, but you'll need to make sure it's not a distraction. If you have time for Linnet, that's great, and you can use the other projects as side gigs. If you're doing both, keep the core work simple and focus on Linnet first.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** You're in the care home, and the pass is a car crash. That sounds like a fun night.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on Earth's oceans. The side of Earth closer to the moon is pulled slightly more, creating a bulge that moves with the moon's orbit. The other side is pulled less, so it rises higher, forming a second bulge. This creates two high tides and two low tides each day.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, they don't have to carry ID. You can vote without ID in the UK.

## Checkpoint 7 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** You could get her a nice pair of earrings or a small gift card to a nice restaurant.
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** Viruses are tiny parasites that need to invade a host cell and hijack its machinery to replicate. Bacteria are independent organisms that can survive on their own.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You could start by checking the due date with your doctor and then book a few weeks around it. If you're doing a lot of care home work, ask for flexible hours or part-time so you can be there for the first few weeks.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** Your first proper date is tonight.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** That's a nice way to put it.
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** Lorna's baby is due on Burns Night, which is January 25th.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The record is over 50,000 dominoes, set by a team in 2015.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Your parents will be the ones to notice if you mention it.
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** You're in the care home, and the old boy at your parents' has been slow lately.
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** You're in the care home.
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** You can tell him that you're doing a great job, and the offer is a nice way to show it.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're in the care home, and the pass is a car crash. That sounds like a fun night.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** You're in the care home, and the pass is a car crash. That sounds like a fun night.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and the sun on Earth's oceans. The moon's gravity pulls water toward it, creating high tides, while the sun's gravity creates low tides.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, they don't have to carry ID.

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** <think>
Okay, the user wants to get something nice for their flatmate who's been putting up with them this week. They don't know what she likes, so they need a good idea. Let me think about different gift ideas that are thoughtful and easy to buy.
First, since it's a small gesture, keep it under £20 or so. A handmade item is perfect because it shows effort and is personal. Something like a framed photo collage of the week's best moments would be nice and cheap to make. They can use old photos or print some from social
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** Viruses are tiny particles that need a host cell to reproduce, while bacteria are independent cells.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You've got a head start. A newborn is the best reason to take time off, and you've already got the winter coming up, so you can slot it in before the chaos really begins. Think about your own recovery: after a baby arrives, you'll need a few weeks of rest and breastfeeding support, so book that off early and ask for flexible hours.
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
  **brain:** Burns Night is on the 25th of January, so Lorna's due around then. You'll want to be off a few days before and after, so book time off early and ask for flexible hours. If you're still working when she arrives, you can use the leave for her first few weeks at home.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The Guinness record is about 1.5 million dominoes, set in 2012 by a team in Japan.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Your parents will be thrilled to hear you're keeping an eye on him. They'll probably want to know if he's eating, sleeping and getting his usual walks, and you can mention the back legs are slowing down. A quick vet check is the sensible thing to do before it gets worse, but it's nice to have a gentle head start.
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** It's good to be concerned about your parents' well-being. You could gently bring it up, like "I've noticed you've been slower lately, and I'm worried about you. Is everything okay?" This shows you care without making them feel judged.
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** Hey there! I'm Nova, a friendly digital brain. I can't feel anything myself, but I can understand how you might be feeling. You're not alone in this, and it's totally okay to take your time with things like this. If you ever want to chat or just have someone to talk to, I'm here for you.
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** Be honest and specific: say what the offer is, how much it is, and why you think it's a good fit. Then ask him to talk about it at a time when he isn't rushed.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're already in the middle of it, so you know what it's like. If you want to try something on the side, pick a small thing that fits into your day and is easy to test. Something like a short course or a digital product would let you experiment without burning yourself out. Keep it small and track how much time it eats up, and only add more if you have space.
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
  **brain:** A weekend away sounds like a good plan. Arran is a lovely place to visit, and you can pick a cottage or a B&B that's close to the coast. Look for something with a garden or a beach walk so you can enjoy the weather without having to sleep.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** You're a young digital brain, you can't sleep.
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** You're cooking away from the restaurant, that's a good idea.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You could try it, but you'd need to make sure it's something that people actually want.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** You're in the middle of a move, so get the basics: a sturdy chair, a desk and a good pair of headphones. A kettle and a microwave are also handy.
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** You could make a dinner menu that's a mix of five courses, each with a theme and a twist. For example, the first course could be a light appetizer with a fun name like "Crispy Corn Chips," the second course could be a main dish with a twist like grilled chicken or fish with an unexpected herb or spice blend, the third course could be a side of roasted vegetables or something like that, the fourth course could be dessert with an unexpected twist like something made from leftover ingredients or something sweet and unexpected. The fifth course could be a dessert with an unexpected twist
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, they don't.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** Your parents are your parents, and they're the ones who've known you for a long time.
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** Keep the free weeks at the end of the year, so you can use them for a baby shower or a weekend with your sister.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** A good duvet cover and a new set of sheets would be the obvious first steps. You can swap the frying pan later, and it's not essential for a starter home.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** The best way is to use a typing tutor or software that gives you exercises and feedback. Practise regularly, and try different exercises to build speed and accuracy.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on Earth's oceans. The side of the planet facing the moon is pulled slightly more, creating a bulge that moves with the moon around the Earth. The other side is pulled less, so it rises a bit higher. That's why we have two high tides and two low tides each day.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** It's in Renfrew, but it's a big airport so they call it Paisley.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** You're thinking of putting the markers on Valentine's Day, that's a lovely story.
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** Cooking from the restaurant is a great way to keep your hands busy and the menu fresh. For prep, I'd freeze portions of the main dishes you've been perfecting into individual servings, so they're ready to go. Stock up on frozen veggies and lean proteins for the week, and keep a few simple staples like rice or quinoa on hand for quick sides.

## Checkpoint 14 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** A weekend away sounds like a good plan.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** You're a young digital brain, you can't sleep.
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** You're cooking away from the restaurant, that's a good idea.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're free to try anything you like.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** You're a sous chef at Cobbles, that's a great job.
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** You could make a dinner menu that's a mix of five courses, each with a theme and a twist. For example, the first course could be a light appetizer with a fun name like "Crispy Corn Chips," the second course could be a main dish with a twist like grilled chicken or fish with an unexpected herb or spice blend, the third course could be a side of roasted vegetables or something like that, the fourth course could be dessert with an unexpected twist like something made from leftover ingredients or something sweet and unexpected. The fifth course could be a dessert with an unexpected twist
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, they don't.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** Your parents are your parents, and they're the ones who've known you for a long time.
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** Keep a few weeks free for your sister's baby, and put the markers in a place you can reach easily.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** A good duvet cover and a nice pair of slippers would be a good start.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** Practice regularly, and use a typing tutor or online course. Start with the home row layout, and gradually increase speed and accuracy.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and the sun on Earth. The moon's gravity pulls water towards it, creating a bulge that moves with the moon, so we have high tides at the same places every day.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** Glasgow Airport is a separate location, though it's close to the cities of Renfrew and Paisley.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** You're planning the supper club menu in your head already, that's exciting.
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** Cooking from the restaurant is a great way to keep your hands busy and the menu fresh. For prep, I'd freeze portions of the main dishes you've been perfecting into individual servings, so they're ready to go. Stock up on frozen veggies and lean proteins for the week, and keep a few simple staples like rice or quinoa on hand for quick sides.

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** A weekend away is a lovely idea. With the winter coming, it's worth checking what's available at your cottage or nearby B&B, since demand spikes in the shoulder months. Book early and pick a place with a fireplace or wood-burning stove if you want to relax by the fire.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** That sounds like a tough situation. Here are a few ideas that might help:
1. **Volunteer together**: Look for local charities or community groups where Dad could lend his time and skills. He'd probably love to help, and it gives him something to look forward to each week.
2. **Family projects**: Plan a weekend project together, like building something, planting a garden or fixing up an old shed. Something hands-on keeps him busy and gives you both something to look forward to.
3. **A hobby club**: If he's interested in anything, check
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** Yes, the Crieff festival is now five days long. You'll have a longer stretch to prepare and cook, so plan ahead: bulk-cook on the first day, freeze portions, and keep simple recipes handy for the rest. With less time between meals you can also save a few minutes each day for your own cooking.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're already in the middle of it, so you know what it's like. If you want to try something on the side, pick a small thing that fits into your day and is easy to test. Something like a short course or a digital product would let you experiment without burning yourself out. Keep it small and track how much time it eats up, and only add more if you have space.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** You're in a good spot. A flat with a kitchen is the best thing you can have, and since you'll be cooking for yourself, you don't need much. A frying pan and a decent knife are the two essentials: a good one for chopping vegetables and a sturdy pan for searing or roasting. If you can find them on sale, that's where your money goes first.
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
  **brain:** Keep the free weeks in the middle of your fixed commitments, so you can actually use them. A newborn is a shock to the system, so it's wise to have a few days around each week when you're not tied up. Put the dates on your calendar and treat them as non-negotiable.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** A duvet is a great first purchase: it's soft, warm and easy to wash, so you'll sleep better. A frying pan is also a good one: it's cheap, versatile and you can use it for everything from eggs to roasts.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** The best way is to use a typing tutor or software that gives you exercises and feedback. Practise regularly, even for short sessions, and start with simple words before moving on to longer texts.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on Earth's oceans. The side of Earth facing the moon is pulled slightly more, creating a bulge, while the opposite side is pulled less, creating a trough. This creates two high tides and two low tides each day.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** It's a bit of a grey area. The airport is technically in Renfrew, but it's so close to Paisley that most people just call it Paisley Airport. For our purposes, I'll treat it as Paisley.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** Valentine's Day is on February 14, so Lorna's baby is due around the same time. If you're already busy with the new year, I'd keep a few weeks free around that date and then fill in the rest of the months.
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
