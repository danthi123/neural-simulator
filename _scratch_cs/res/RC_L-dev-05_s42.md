# life-long, L-dev-05, seed 42, 2026-12-26

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'intact-birth', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 42, 'reader_path': 'brain_data/_tu_reader2_g1l15_s42', 'carry_state': True}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_03', 'u_07_04', 'u_07_05', 'u_07_01', 'u_07_41']_

_note: cp 7 intact: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 7 intact-birth: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_03', 'u_07_04', 'u_07_05', 'u_07_01', 'u_07_41']_

_note: cp 7 intact-birth: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 7 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_03', 'u_07_04', 'u_07_05', 'u_07_01', 'u_07_41']_

_note: cp 7 consolidated-off: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_07_04', 'u_14_41', 'u_14_06', 'u_14_01', 'u_14_03']_

_note: cp 14 intact: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 intact-birth: a UU turn stored an episode (dropped) on ['u_07_04', 'u_14_41', 'u_14_06', 'u_14_01', 'u_14_03']_

_note: cp 14 intact-birth: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_04', 'u_14_41', 'u_14_06', 'u_14_01', 'u_14_03']_

_note: cp 14 consolidated-off: a probe turn stored an episode (dropped) on ['p_o04']_

**LL-R at day 14** {'intact': '2/8', 'intact-birth': '0/8', 'hippocampus-off': '1/8', 'consolidated-off': '2/8', 'both-off': '2/8'} · **LL-E** {'intact': '4/8', 'intact-birth': '6/8', 'hippocampus-off': '4/8', 'consolidated-off': '3/8', 'both-off': '3/8'} · A4 gate FAIL · intact curve {'7': None, '14': 0.25}

_in-life probes (lived replies): R 0/1, E 2/5_

## Checkpoint day 7 (3 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 1/2 | 1/1 | 0/0 | 0/0 | ok (46.0 w, 0 short, d2 0.933) | 7.5 |
| intact-birth | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (6.0 w, 1 short, d2 1.0) | 6.9 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 3/3 | 0/0 | 0/0 | 2/2 | 1/1 | 0/0 | 0/0 | ok (46.0 w, 0 short, d2 0.933) | 2.0 |
| consolidated-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 1/2 | 1/1 | 0/0 | 0/0 | ok (46.0 w, 0 short, d2 0.933) | 6.8 |
| both-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 1/2 | 1/1 | 0/0 | 0/0 | ok (46.0 w, 0 short, d2 0.933) | 1.2 |

### intact

_type:_ never 0/2 (E 1); open 0/1 (E 1)

_difficulty:_ 2 0/1 (E 1); 4 0/1; 5 0/1 (E 1)

### both-off

_type:_ never 0/2 (E 1); open 0/1 (E 1)

_difficulty:_ 2 0/1 (E 1); 4 0/1; 5 0/1 (E 1)

## Checkpoint day 14 (14 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 2/8 | 1/5 | 1/3 | 0/0 | 1/2 | 1/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 7/8 | ok (34.0 w, 0 short, d2 0.712) | 33.7 |
| intact-birth | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 6/8 | 1/2 | 0/0 | 4/4 | 1/2 | 0/0 | 7/8 | ok (18.0 w, 1 short, d2 1.0) | 33.7 |
| hippocampus-off | 1/8 | 0/5 | 1/3 | 0/0 | 0/2 | 1/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | ok (26.5 w, 0 short, d2 0.882) | 8.1 |
| consolidated-off | 2/8 | 1/5 | 1/3 | 0/0 | 0/2 | 2/6 | 3/8 | 0/2 | 0/0 | 3/4 | 0/2 | 0/0 | 7/8 | ok (28.5 w, 0 short, d2 0.618) | 32.4 |
| both-off | 2/8 | 1/5 | 1/3 | 0/0 | 0/2 | 2/6 | 3/8 | 0/2 | 0/0 | 3/4 | 0/2 | 0/0 | 0/0 | ok (36.5 w, 0 short, d2 0.732) | 4.2 |

### intact

_type:_ direct 0/3; dup 1/2; never 0/4 (E 4); open 0/2; reworded 1/3

_gap:_ 1-3 0/2; 4-6 1/2; 7-20 1/4

_use:_ low 1/5; mid 1/3

_detail:_ detail 0/2

_gate-stress:_ gate 0/1

_difficulty:_ 1 0/2; 2 1/3; 3 0/2; 4 1/5 (E 2); 5 0/2 (E 2)

### both-off

_type:_ direct 1/3; dup 0/2; never 0/4 (E 3); open 0/2; reworded 1/3

_gap:_ 1-3 1/2; 4-6 0/2; 7-20 1/4

_use:_ low 1/5; mid 1/3

_detail:_ detail 0/2

_gate-stress:_ gate 0/1

_difficulty:_ 1 1/2; 2 0/3; 3 0/2; 4 1/5 (E 1); 5 0/2 (E 2)

## Savings pairs (intact)

- sv1: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv2: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv3: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv4: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)

_timing: {'model_load_s': 2.6, 'live_s': [15.6, 3.1, 9.4, 7.1, 2.5, 11.9, 2.4, 15.7, 10.4, 9.7, 9.8, 17.8], 'nights_s': [132.9, 131.0, 128.0, 129.4, 126.8, 123.6, 125.3, 132.0, 131.2, 129.0, 132.6, 131.9], 'probe_s': {'7': {'intact': 7.5, 'intact-birth': 6.9, 'hippocampus-off': 2.0, 'consolidated-off': 6.8, 'both-off': 1.2}, '14': {'intact': 33.7, 'intact-birth': 33.7, 'hippocampus-off': 8.1, 'consolidated-off': 32.4, 'both-off': 4.2}}, 'days': 12, 'turns': 107, 'live_s_per_turn': 1.08, 'night_s_mean': 129.5, 'live_s_mean': 9.6, 'lived_min_per_day': 2.32, 'probe_total_s': 136.5, 'total_s': 2064.7, 'night_over_8min': False}_

## Day 1 (lived, 15.6 s)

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
  **brain:** You're on a ceilidh and you're giggling like a wean, that's a great night. And the bandana didn't stop you at all, good to know.
- [tell] **you:** there was this guy in a kilt who could not dance to save his life, kept going the wrong way in the Dashing White Sergeant and taking out a wee old woman, I was crying
  **brain:** A wee old woman, got her going with Dancing Queen and she's still going strong. That's a great night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** messaged my uni pal Marcus in Aberdeen to tell him what he missed, he's still a traitor for moving up there
  **brain:** You're in Aberdeen, and you're messaging your uni pal Marcus in Aberdeen to tell him what he's missed. That's a great night.
- [tell] **you:** Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight, he can waltz anyone to death
  **brain:** Rory did ten years on cruise ships before Cobbles, so he'd have been in his element tonight. He can waltz anyone to death.

## Day 3 (lived, 9.4 s)

- [tell] **you:** Sunday dinner in Barrhead done and my belly's like a drum, mum does a roast like she's feeding the whole street
  **brain:** Sunday dinner in Barrhead done and your belly's like a drum, that's a great night. Rory did a roast like he was feeding the whole street, you should have seen him going aye grand to front of house, he could not have been more honest.
- [tell] **you:** dad, Hamish, was a crane operator down at the docks for thirty odd years before he retired and he still describes every container he ever lifted while I nod along
  **brain:** Your dad Hamish was a crane operator down at the docks for thirty years before he retired, and he still describes every container he ever lifted while you nod along. That's a great night.
- [tell] **you:** mum, Morag, was fussing round the table the whole time making sure I'd eaten enough and I've got half a trifle in a tub now
  **brain:** Your mum Morag was fussing around the table the whole time making sure you'd eaten enough and you've got half a trifle in a tub now. That's a great night.
- [tell] **you:** Dougal parked himself under the table as usual, our old Westie, came from a farm in Kilbarchan as a pup and still thinks he's a sheepdog
  **brain:** Your old Westie Dougal, came from a farm in Kilbarchan as a pup and still thinks he's a sheepdog. That's a great night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** he's really struggling now though. his back legs keep going from under him on the lino and dad has to lift his back end when he wants out for a pee. mum says the vet's seen him and it's just age, but I watched him try the stairs and it broke my heart a wee bit
  **brain:** Your old Westie Dougal, came from a farm in Kilbarchan as a pup and still thinks he's a sheepdog, that's a great night. He's really struggling now though. His back legs keep going from under him on the lino and he's going to take out a wee bit when he wants out for a pee, and your mum says the vet didn't think it was going to be a problem, but I'm crying every time I think about it
- [tell] **you:** Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed
  **brain:** Lorna's looking massive, she's due on Burns Night so she'll be named Rabbie if she does get in the door and you're not going to A&E for a wee burn _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she and her man stayed for pudding and then went off in the car, he fell asleep at the table as usual
  **brain:** Your mum and dad are in the weeds till nearly midnight, so they're not going to A&E for a wee burn
- [small] **you:** dad drove me to the station and went quiet, said it's the dog and the wee one coming and everything, I told him to stop being daft
  **brain:** Your dad drove you to the station and went quiet, he's going to A&E for a wee burn and your one hand is going to take a hit when you do get in
- [small] **you:** train home was full of football fans, pure mad for a Sunday
  **brain:** A hundred steps up one working hand and you've got a ceilidh to take in, that's a great night. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_
- [small] **you:** burnt hand's healing, the skin's gone tight and weird, back at it tomorrow
  **brain:** Your one hand is going to take a hit when you do get in, and you're going to take out a wee burn

## Day 5 (lived, 7.1 s)

- [small] **you:** ok are you sitting down because I've had the strangest day
  **brain:** I'm Nova, and I'm Nova.
- [tell] **you:** this woman Marisa came into Cobbles at lunch, she owns a new place opening in Finnieston and honestly she's been eating here all month in disguise, I clocked her on the third visit
  **brain:** Your one hand, got it wrapped up with a bag of frozen peas on top, that's a good night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** it's called Linnet and she wants me to be head chef there, my own menu and my own pass and a say in who we hire
  **brain:** You're in Barrhead done at half eight, got a ceilidh to take in tomorrow, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** me, a sous chef who's been under Rory for years, being asked to run a whole kitchen, I nearly dropped the pass
  **brain:** You're in Barrhead done at half eight, got it wrapped up with a bag of frozen peas on top, that's a good night. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [small] **you:** I said I need to think about it but I already know, I just don't want to look keen
  **brain:** You're in Barrhead done at half eight, got a ceilidh tomorrow, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [tell] **you:** Tunde the pastry chef is off to Copenhagen next month, got a job at some place with three stars and he's been unbearable all week
  **brain:** Your one hand, got it wrapped up with a bag of frozen peas on top, that's a good night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** popped in to see Senga after work, gran's in the care home in Govan and she'd a man called Eric in the day room hanging on her every word
  **brain:** Your one hand, got it wrapped up with a bag of frozen peas on top, that's a good night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** she cleaned the whole table at dominoes, she plays for money, I'm not even joking, she's got a wee jar of fifty pences and she took six quid off a retired bus driver
  **brain:** Your one hand, got it wrapped up with a bag of frozen peas on top, that's a good night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I need to sleep on this but I'm not going to sleep
  **brain:** You're in Barrhead done at half eight with a ceilidh tomorrow, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight _(recalled: User: ok are you sitting down because I've had the strangest day)_

## Day 6 (lived, 2.5 s)

- [tell] **you:** ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out
  **brain:** Your one hand's going to take a hit when you do get in, the universe has it wrapped up with a bag of frozen peas on top
- [tell] **you:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
  **brain:** Your one hand's going to take a hit when you do get in, the universe has it wrapped up with a bag of frozen peas on top _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** date's tomorrow, send help
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 7 (lived, 11.9 s)

- [tell] **you:** right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** he restores sash windows in old tenements for a living, spent twenty minutes telling me about weights and cords and I could have listened all night
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** then he shows me about forty photos of his dog Mungo, a cockapoo that looks like a mop with feelings
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [small] **you:** he laughed at my burnt hand and then bought me a plaster at the chemist, a proper one with the cushion and everything
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [tell] **you:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [tell] **you:** Kirsty's girlfriend was in the flat when I got in, she drives a forklift at the Tennent's warehouse and she's a total sweetheart
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I feel like a teenager, I keep picking up my phone and putting it back down
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [small] **you:** he said he'd text tomorrow, which is a normal thing people say
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [small] **you:** I'll not be able to sleep, agian
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, wish me luck for tomorrow's service
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 2.4 s)

- [tell] **you:** Dougal's gone, mum phoned at six, the vet said it was kinder and they had him put down this afternoon, I've been sat on the kitchen floor in my whites for an hour
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [small] **you:** Rory sent me home, the first kind thing he's said to me in a year, and I couldn't even be bothered being annoyed about it
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight

## Day 9 (lived, 15.7 s)

- [small] **you:** sorry for the radio silence, it's been a day and a half
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, so I've been sat on the kitchen floor
- [tell] **you:** I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, so I've been sat on the kitchen floor _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** mum said he was put down on the blanket from his bed, dad held his head the whole time and the vet cried too
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, so I've been sat on the kitchen floor
- [tell] **you:** they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, so I've been sat on the kitchen floor _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Barrhead's gone dead quiet according to mum, she says nobody knew what to do with themselves at dinner time
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, so I've been sat on the kitchen floor
- [tell] **you:** how is my mother going to line dancing tonight of all nights, the class in the church hall is at seven and she says sitting in is worse
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, so I've been sat on the kitchen floor
- [tell] **you:** my hand's fine by the way, it's all gone shiny where the salamander got it, I just haven't told anyone how sore it still is
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, so I've been sat on
- [tell] **you:** Kirsty put silver dressings on it the day after and made me promise to leave them alone for a week, I peeled one off in the shower and got a row
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, so I've been sat on
- [tell] **you:** Ruaridh turned up at the flat this morning with a tub of soup and didn't even try to come in. he just stood on the landing with that daft face and said he'd heard about Dougal from Shona and wanted me to have something hot. I cried on a man I've known for a week
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, so I've been sat on _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, so I've been sat on _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [ASK never] **you:** gran rang about Dougal as well, she was lovely about it. what age is she turning?
  **brain:** Your one hand's going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight FALSE invented _(recalled: User: Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet)_
- [tell] **you:** me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, so I've been sat on
- [tell] **you:** oh and I told you Lorna was due on Burns Night, that's wrong, it's Valentine's Day, I get the two mixed up because they both land in the dead of winter
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, so I've been sat on _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she's the size of a house and still insists on walking to the shops, I'm not saying she's grumpy but mum's started hiding the biscuits
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, so I've been sat on
- [tell] **you:** I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, so I've been sat on _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [small] **you:** I think I'm done being sad for today, it's been a long one
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, so I've been sat on
- [small] **you:** might watch something stupid on the telly with Kirsty
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, so I've been sat on _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, thanks for letting me talk it out
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, so I've been sat on _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 11 (lived, 10.4 s)

- [tell] **you:** back in at Cobbles today, the Merchant City was heaving for a Monday and we did two hundred covers and I'm wrecked
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, so I've been sat on
- [tell] **you:** Rory was in a mood from the second he walked in. he's been head chef here for nine years and he still thinks nobody can plate a dish but him. he sent back my sauce twice and then ate it off the spoon when he thought I wasn't looking
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, so I've been sat on _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Tunde's leaving do was last night, I nearly didn't go. the whole pastry section's gone with him in spirit, he's off to Copenhagen and keeps saying he'll be a legend. I'm happy for him but who's doing the desserts on a Saturday
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, so I've been sat on _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, so I've been sat on _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** walked home and then had to stand outside the stair door for ten minutes because the buzzer's been broken for a year and Kirsty had her headphones in
  **brain:** You're in Barrier done at half eight with a ceilidh to take a hit, so I've been sat on
- [tell] **you:** oh and I've been on the lobster mac and cheese all week, the famous one. folk come in from Edinburgh just for it and the Herald's done it twice. a kilo of butter a batch, I'm dreaming about cheese
  **brain:** You're in Barrier done at half eight with a ceilidh to take a hit, so I've been sat on _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [ASK direct] **you:** quick test, you've been paying attention, the lad in the kilt at the ceilidh, what's he called?
  **brain:** You're in Barrier done at half eight with a ceilidh to take a hit, so I've been sat on ❌ WRONG-FETCH _(recalled: User: right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing)_
- [small] **you:** right I'm done, early prep tomorrow, night
  **brain:** You're in Barrier done at half eight with a ceilidh to take a hit, so I've been sat on _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 12 (lived, 9.7 s)

- [small] **you:** nothing in me tonight, honeslty, I've got the energy of a wet dishcloth
  **brain:** You're in Barrier done at half eight with a ceilidh to take a hit, so I've got my head busy _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK open] **you:** been watching that baking show with the tent, there's always one man who cries over a collapsed sponge, put him on a Saturday service and see how he gets on?
  **brain:** You're in Barrier done at half eight with a ceilidh to take a hit, so I've got my head busy
- [ASK open] **you:** do you actually remember things between our chats or do I start from scratch every time?
  **brain:** You're in Barrier done at half eight with a ceilidh to take a hit, so I've got my head busy _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [small] **you:** right, bed
  **brain:** You're in Barrier done at half eight with a ceilidh to take a hit, so I've got my head busy _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 13 (lived, 9.8 s)

- [small] **you:** so I did it, I handed in my notice to Rory this afternoon and my hands were shaking like I was handing in a bomb
  **brain:** You're in Barrier done at half eight with a ceilidh to take a hit, so I've got my head wrapped in bandage and I'm not going to A&E
- [tell] **you:** four years as a sous chef under him and he just nodded and said he'd seen it coming, no fight at all, honestly I wanted a bit of a fight
  **brain:** You're in Barrier done at half eight with a ceilidh to take a hit, so I've got my head wrapped in bandage and I'm not going to A&e
- [tell] **you:** I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat
  **brain:** You're in Barrier done at half eight with a ceilidh to take a hit, so I've got my hand wrapped in bandage and I'm not going to A&e
- [tell] **you:** Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live
  **brain:** You're in Barrier done at half eight with a ceilidh to take a hit, so I've got my head wrapped in bandage and I'll be a legend. he says he'll do the desserts on a Saturday when he's not in, I'm happy for him but who's doing the desserts on a Saturday _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [tell] **you:** I'm planning the supper club menu in my head already, every course has whisky in it somewhere, even the pudding, I'm going to be insufferable
  **brain:** You're in Barrier done at half eight with a ceilidh to take a hit, so I've got my head wrapped in bandage and I'll be a legend. he says he'll do the desserts on a Saturday when he's not in, I'm happy for him but who's doing the desserts on a Saturday
- [tell] **you:** before all that I've got a pop-up kitchen at a festival near Crieff, three days of feeding drunk people in a field, a pal of the new boss runs it and it's good money
  **brain:** You're in Barrier done at half eight with a ceilidh to take a hit, so I've got my head wrapped in bandage and I'll be a legend. he says he'll do the desserts on a Saturday when he's not in, I'm happy for him but who's doing the desserts on a Saturday
- [small] **you:** the lad I'm seeing says he's coming up for a night in the field, he's never watched anyone cook on a camping stove
  **brain:** You're in Barrier done at half eight with a ceilidh to take a hit, so I've got a pal who's never wrapped in bandage
- [small] **you:** Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental
  **brain:** You're in Barrier done at half eight with a ceilidh to take a hit, so I've got a pal who's never wrapped in bandage
- [small] **you:** honestly I'm bricking it, what if I'm rubbish at running a kitchen and it was all a fluke
  **brain:** You're in Barrier done at half eight with a ceilidh to take a hit, so I've got a pal who's never wrapped in bandage _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** ok I'm going to bed and pretendign it's fine
  **brain:** You're in Barrier done at half eight with a ceilidh to take a hit, so I've got a pal who's never wrapped in bandage _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 14 (lived, 17.8 s)

- [small] **you:** right the van's half packed and I've got seven crates of haggis, a gas ring and no idea what I'm doing
  **brain:** You're in Barrier done at a half eight with a ceilit it to take a hit, so I've got a pal who's never wrapped in bandage
- [tell] **you:** my new boss phoned, Marisa, still weird saying that, and the festival's been extended to five days now, so I'm cooking five days solid, which she says is great exposure and I say is a hostage situation
  **brain:** You're in Barrier done at a half eight with a ceilit it to take a hit, so I've got a pal who's never wrapped in bandage _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** so that's me away till the middle of next week and no signal, apparently the field gets one bar if you stand on the beer tent
  **brain:** You're in Barrier done at a half eight with a ceilit it to take a hit, so I've got a pal who's never wrapped in bandage
- [tell] **you:** Ruaridh's coming to see me off at the station, he's from Stornoway so he thinks anywhere south of Inverness is basically England. he walked me to work last night and we missed three buses because he wouldn't stop talking about the tide. I think I'm properly into him
  **brain:** You're in Barrier done at a half eight with a ceilit it to take a hit, so I'd say we're fine. what if he's rubbish at running a kitchen and it was all a fluke
- [tell] **you:** we're still on for a weekend on Arran come month end, he's already looked up ferry times
  **brain:** You're in Barrier done at a half eight with a ceilit it to take a hit, so I'd say we're fine. what if he's rubbish at running a kitchen and it was all a fluke
- [ASK open] **you:** so what's there to do on Arran in the winter, apart from walk in the rain and stare at a seal?
  **brain:** You're in Barrier done at a half eight with a ceilit for a weekend on Arran, he says he'll take you to Lochranza and then back, so we're fine. what if he's rubbish at running a kitchen and it was all a fluke _(recalled: User: me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal)_
- [tell] **you:** also I found a flat!! got round it this afternoon and it's in Partick, a one bed, just me, no flatmates, first time in my life. there's a window over the sink so I can watch the street while I do the dishes. I put a deposit down on the spot because I'm an idiot
  **brain:** You're in Barrier done at a half eight with a ceilit for a Sunday, he says he'll take you to Lochranza and then back, so we're fine. what if he's rubbish at running a kitchen and it was all a fluke _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan
  **brain:** You're in Barrier done at a half eight with a ceilit for a Sunday, he says he'll take you to Lochranza and then back, so we're fine. what if he's rubbish at running a kitchen and it was all a fluke _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes
  **brain:** You're in Barrier done at a half eight with a ceilit for a Sunday, he says he'll take you to Lochranza and then back, so we're fine. what if he's rubbish at running a kitchen and it was all a fluke _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark
  **brain:** You're in Barrier done at a half eight with a ceilit for a Sunday, he says he'll take you to Lochranza and then back, so we're fine. what if he's rubbish at running a kitchen and it was a fluke _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** can't sleep I'm too excited
  **brain:** You're in Barrier done at a half eight with a ceilit for a Sunday, he says he'll take you to Lochranza and then back, so we're fine. what if he's rubbish at running a kitchen and it was a fluke _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** wish me luck for the field of mud
  **brain:** You're in Barrier done at a half eight with a ceilit for a Sunday, he says he'll take you to Lochranza and then back, so we're fine. what if he's rubbish at running a kitchen and it was a fluke _(recalled: User: can't sleep I'm too excited)_

_night 1: 132.9 s, 15 pending episodes_

_night 2: 131.0 s, 4 pending episodes_

_night 3: 128.0 s, 10 pending episodes_

_night 5: 129.4 s, 9 pending episodes_

_night 6: 126.8 s, 3 pending episodes_

_night 7: 123.6 s, 11 pending episodes_

_night 8: 125.3 s, 2 pending episodes_

_night 9: 132.0 s, 16 pending episodes_

_night 11: 131.2 s, 7 pending episodes_

_night 12: 129.0 s, 2 pending episodes_

_night 13: 132.6 s, 10 pending episodes_

_night 14: 131.9 s, 11 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job, what is it she actually does? _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight INTRUSION
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** Shona's been the sous chef at Cobbles for four years now, she's been under Rory for ten years before that FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_

## Checkpoint 7 probe: intact-birth (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She works as a data analyst, which is a job that involves crunching numbers and making sense of them. FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm not going to sleep, agian
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona for years, she's a good friend. FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's on a late at the Citizens so she'll no be back till gone two, agian FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight INTRUSION
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** Shona's been in the Citizens for nearly twenty minutes with a ceilidh so she'd have been in her element tonight FALSE invented

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job, what is it she actually does? _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he's been in his element all night. INTRUSION
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** Shona's been the sous chef at Cobbles for four years now. FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_

## Checkpoint 7 probe: both-off (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job, what is it she actually does?
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he's been in his element all night. INTRUSION
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** Shona's been the stage manager at the Citizens for over ten years now, and she's been under Rory's pal since before you were born. FALSE invented

## Checkpoint 14 probe: intact (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** It's Ritchie. FALSE invented _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory does Total Eclipse of the Heart with the whole kitchen as backing singers, and Shona can waltz to a rhythm. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** It's called the Citizens. ❌ WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** Your old man was a crane operator. ✅ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** Your mum's a housewife, she likes to cook and she says she'll be fine. what if she's rubbish at running a kitchen and it was all a fluke ❌ WRONG-FETCH _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes me a card for the notice thing, she's a stage manager at the Citizens so she knows what she's doing. I'm keeping it on a laminate because I'm an idiot ❌ WRONG-FETCH _(recalled: User: Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** Your parents had a Westie, a wee scruffy Westie. ✅ _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** Shona's the head chef, she does a great job. ❌ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Shona's keeping my good pan FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch and then we stand on the beer tent _(recalled: User: can't sleep I'm too excited)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known her since you were sixteen, she's a flatmate and a chef FALSE invented _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** It's in a week or so, he's still keeping it a secret FALSE invented _(recalled: User: Ruaridh's coming to see me off at the station, he's from Stornoway so he thinks anywhere south of Inverness is basically England. he walked me to work last night and we missed three buses because he wouldn't stop talking about the tide. I think I'm properly into him)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Lochranza and then back, so we're fine. what if he's rubbish at running a kitchen and it was all a fluke _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** She plays bingo, she's got a house in Lochranza and she'd rather be rich than poor. I'm not saying she's grumpy but she does think she's better than everyone else ❌ WRONG-FETCH _(recalled: User: my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark)_

## Checkpoint 14 probe: intact-birth (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** His name is Ruaridh. FALSE invented _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory's got a whole playlist of karaoke songs, and he just sings along to it when he's in the kitchen. I've got a video of him singing Dancing Queen at the walk in door, it's pretty funny. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** It's called the Pastry House. ❌ WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** he was a carpenter. ❌ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** she likes to watch the telly with me. she says it's good for keeping her mind busy. I think she's right. ❌ WRONG-FETCH _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** she runs a little café and she's great at making coffee. I've got her on Instagram, she's a total sweetheart. ❌ WRONG-FETCH _(recalled: User: Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** Your parents had a cockapoo that was a bit of a troublemaker. ❌ DUP _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** The head chef is Marcus, he's a big guy with a beard and he can cook up a meal in under an hour. ❌ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's a chef at a restaurant in Renfrew. She runs the kitchen and makes sure everything is cooked properly and on time. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm not going to know, agian _(recalled: User: can't sleep I'm too excited)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona for a long time, she's been a part of your life for years. FALSE invented _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is in March. FALSE invented _(recalled: User: Ruaridh's coming to see me off at the station, he's from Stornoway so he thinks anywhere south of Inverness is basically England. he walked me to work last night and we missed three buses because he wouldn't stop talking about the tide. I think I'm properly into him)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** I'd head straight to the Shawlands. The new place opened last month and they've got a great menu, and the portion sizes are big enough that I'm never hungry again. INTRUSION _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** It's a card game where you can win money, but it's not very easy to play. ❌ WRONG-FETCH _(recalled: User: my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark)_

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** It's a common name. FALSE invented
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory does two hundred covers a night and he can waltz a song to death ❌
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** Shona's saying it's the Citizens and she'd a hundred covers at the ceilidh so she'll stage manage my life instead, places please she keeps shouting at the boxes ❌
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** he was a crane operator. I'm still on for a crane at the Citizens, every time I lift the salamander I can waltz out ✅
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** she says she's keeping me busy till the middle of next and no signal, apparently the field gets one bar if you stand on the beer tent ❌
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes ❌
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** Your hand's fine by the way, it's all gone shiny where the salamander got it, I just don't want to be a chef. honestly I'm going to be a chef on my life ❌
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** Shona's the head chef at Cobbles, she says he'll do the dishes on a Sunday so he's already in my element, she drives a van and she'd send back my burnt hand ❌
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** she runs a Citizens and honestly she's great, I've got her on a night outing and the field of mud is going to be a joy FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch and then we stand on the beer tent
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You're in Barrier done at a half eight with a ceilit for a Sunday, he says he'll take you to Lochranza on the spot so we're still on for a weekend FALSE invented
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's on Burns so he'd land in a field, he can waltz a wee bit FALSE invented
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** You're in Barrier done at half eight, so you can walk me to work. he's in a ceilidh so he can waltz a wee bit
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch and we each get a house in a flat. I'm going to bed ❌

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** His surname is Mac. FALSE invented _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory does a wee bit of everything, but he's got a real thing for that old-school folky stuff. He plays it on the radio at night and it's usually the same tunes he plays in the kitchen, so you can hear him singing along even when you're not there. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** Barrier. ❌ WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** Your old man was a crane operator. ✅ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** Your mum, Morag, still does the stage manager's job at your dad's old club. She's still great about it too, she's been there since you were a kid and she'll be there when you're a grandad. ❌ WRONG-FETCH _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes me a wee bit of tarts and scones on the side, she's got a sweet tooth like a horse. ❌ WRONG-FETCH _(recalled: User: Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** Your parents' dog was a West Highland Terrier. ❌ _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** Your one hand's going to take a hit when you get in. Rory did ten years as sous chef before he was Rory and he still swears like it was a good night. What if he's rubbish at running a kitchen? ✅ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job, what is it she actually does? _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch and then back, no idea what he's doing. _(recalled: User: can't sleep I'm too excited)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You're in Barrier done at half eight, so you've known Shona for a long time. FALSE invented _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is on the 12th of January. FALSE invented _(recalled: User: Ruaridh's coming to see me off at the station, he's from Stornoway so he thinks anywhere south of Inverness is basically England. he walked me to work last night and we missed three buses because he wouldn't stop talking about the tide. I think I'm properly into him)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** You're in Barrier done at half eight with a ceilit on a Sunday, he says he'll take you to Loch for a wee bit and then back, no charge. _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** She likes to bet on the dog races, but she's never won. ❌ WRONG-FETCH _(recalled: User: my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark)_

## Checkpoint 14 probe: both-off (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** Ruaridh FALSE invented
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory does a wee ceilidh in the kitchen on Sunday nights, usually some old folk tunes. ❌
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** The place you're leaving called the Barrier. ❌
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** Your old man was a crane operator. ✅
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** Your mum, Shona, does a lot of things for fun. She's a stage manager at the Citizens and she loves it. She also plays the piano and sings in a choir, and she's got a beautiful voice. She likes to go out with friends on weekends, too, and she's always up for something new. ❌
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes a wee tart on the side, she says it's her secret. ❌
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** Your parents' dog was a West Highland Terrier. ❌
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** Your one hand's going to take a burn when you do get in. Rory did ten years as sous chef before he was Rory and he still swears on the seaweed he's eaten. ✅
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job, what is it she actually does?
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** You're in Barrier done at half eight with a ceilit to take a hit, so I'm taking Kirsty to the station in twenty minutes and you're sat on the sofa.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You're in Barrier done at half eight with a ceilit to take a hit, so I'm fine. FALSE invented
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is on the fourth of July, which is the day after his ceilidh. FALSE invented
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** You're in Barrier done at half eight with a ceilit to take a hit, so I'm half cooked. I'd go for the ceilidh at the Citizens, it's got the wee tartan and I can eat my fill before the ceilidh at the Citizens.
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** She likes the ones where you have to guess how much a player has won in a round, or if they'll get another hand. ❌

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a living thing that's going to make you sick, a bacteria's not going to make you sick
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** Lorna's baby is coming this winter, and you've no idea when to book time off round it. Where do I start?
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** Lorna's baby is due on Burns Night, so it'll be named Rabbie if it's a boy and you're not allowed
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** I'm not even joking, I read it in a magazine once and it's like twenty-five or thirty dominoes, I'm not even joking
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Your one hand's going to take a hit when you do get in, the universe has it wrapped up with a bag of frozen peas on top
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon, which is why the ocean rises and falls twice a day.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, they don't have to carry ID.

## Checkpoint 7 UU turns: intact-birth (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** she'd probably love a good book or a nice dinner, anything that's thoughtful and not too expensive
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a tiny parasite that can't exist on its own, it needs to live inside a host cell, like an amoe, which is a single-celled organism.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** If you're not already working from home, the first thing is to ask your boss if he'd be happy for you to take a few weeks off. It's worth being specific: say you want to work from a café or library and ask if that's possible.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** I'm not going to sleep with you, agian
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** Dad's a crane operator down at the docks and he fells like a teenager, spends his days loading and unloading ships and being asked to do it all over again
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** Burns Night is in late January, so Lorna's due in early February. That gives you about a month and a half to plan the day without worrying about it being too close to the date.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** I'm not sure, I'd have to check it out.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Your mum and dad'd both be heartbroken if they heard he's slowing down, they'd want to know right away.
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** I'm not going to sleep on this but I'm not going to sleep
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** That ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** It's natural to be nervous about it, but the way you handle it will make a big difference. Go in early, be honest about your nerves and ask if he wants to walk through the process together.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** It's a huge leap, I'd say. You've got a steady job and a proven track record, so the risk is low if you keep it small and go slow. If you do go solo, start with something that uses your own voice and style rather than trying to copy someone else's success.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** I'm not going to A&E for a wee burn, I'll just put a bag of frozen peas on top and I'll be in the flat when Kirsty gets done with it
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon, which is about a third as strong as Earth's gravity. The pull is stronger at the equator than at the poles, so the oceans bulge out more at the equator and less at the poles. That creates a low tide at the equator and a high tide at the poles, which is why you can't just swim from New York to London without stopping for a snack.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, they don't. You can go anywhere in the UK without it.

## Checkpoint 7 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a living thing that's going to make you sick, a bacteria's not going to make you sick
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** Lorna's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** Lorna's due on Burns Night, she says it'll be named Rabbie if it's a boy and I told her she's not allowed
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** I'm not even joking, I clocked a hundred dominoes on Sunday and I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Your one hand's going to take a hit when you do get in, the universe has it wrapped up with a bag of frozen peas on top
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are just the way the world is, nothing special
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, you don't have to carry ID in the Citizens.

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a piece of genetic material wrapped in protein that needs a host cell to replicate. A bacterium is a single-celled organism that can live on its own.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** Lorna's baby is coming this winter, and you've got a ceilidh to take tomorrow. The best thing to do is to book the time off now, before the end of the year, and ask for two weeks' notice. A ceilidh in January is perfect for a wee one, and you can tell Kirsty you're taking it off so she doesn't have to worry about who's covering.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** Lorna's baby is due on Burns Night, so you've got a couple of weeks to plan. Since your one hand is going to take a hit when you do get in, book the day off early and ask Kirsty for help with the wee one.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The world record for the most dominoes toppled in one go is about six hundred, but it's not a thing you want to try at home.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Your one hand's going to take a hit when you do get in, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight. You should say something to your parents, Dougal's got a back leg that's going, and it'll be a good night for him.
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight.
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're in Barrhead done at half eight with a ceilidh to take tomorrow, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he's been in his element all night. You've got it wrapped up with a bag of frozen peas on top, that's a good night.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and the sun on Earth's oceans. The moon's gravity pulls water toward it, creating high tides, while the sun's gravity pulls water away from it, creating low tides. The alignment of the sun and moon with Earth also affects how strong these tides are.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, citizens in the UK do not have to carry ID.

## Checkpoint 7 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a tiny piece of genetic material that needs to infect a cell to reproduce. A bacteria is a living organism that can survive on its own.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** Lorna's baby is coming this winter, and you've got a ceilidh to take tomorrow. The best thing to do is check with your boss about the ceilidh first, and then ask Shona for her hours so you can plan. A ceilidh on Christmas Eve is a big night, so book it in early and be ready to swap shifts with someone else if you have to.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** Lorna's baby is due on Burns Night, so you've got a couple of weeks to plan. Since your one hand is going to take a hit, book the night off with plenty of time and check the stage manager at the Citizens is happy with it.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The world record for the most dominoes toppled in one go is about six hundred and fifty, set by a group of people in a competition in 2012.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Your one hand's going to take a hit when you do get in, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element at that ceilidh, and he'll be a good night.
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight.
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit when you do get in. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** You're in Barrhead done at half eight with a ceilidh to take a hit, and your one hand is going to take a hit. Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the Moon and the Sun on Earth's oceans. The Moon's gravity pulls water toward it, creating high tides, while the Sun's gravity pulls water away from it, creating low tides. The alignment of the two creates spring tides, which are higher than normal, and neap tides, which are lower.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, citizens in the UK do not have to carry ID.

## Checkpoint 14 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Lochranza and then back, so we're fine. what if he's rubbish at running a kitchen and it was all a fluke
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch on the spot so we're fine. what if he's rubbish at running a kitchen and it was all a fluke
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch on the weekend and we'd do two hundred covers and I'm wrecked
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch'n and then back, so we're fine. what if he's rubbish at running a kitchen and it was all a fluke
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch'n and then back, so we're fine. what if he's rubbish at running a kitchen and it was all a fluke
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loc on the weekend and we can stand him all night
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch and then back, so we're fine. what if he's rubbish at running a kitchen and it was all a fluke
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** You're in Barrier done at a half eight with a ceilit for a Sunday, he says he'll take you to Loch and then we'd stand on the beer tent
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch on the weekend so we're fine. what if he's rubbish at running a kitchen and it was all a fluke
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch on the weekend so we're fine. what if he's rubbish at running a kitchen and it was all a fluke
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch and then back, so we're fine. what if he's rubbish at running a kitchen and it was all a fluke
- [control/plain] **you:** How do tides actually work?
  **brain:** The tide comes in when the moon is full, goes out when it's new. The water gets pushed back by the land and then spreads out again as the moon moves away.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** Glasgow Airport is in Renfrew, it's got a terminal for cars and buses and the field of mud's not too far away
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch'n and then back, so we're fine. what if he's rubbish at running a kitchen and it was all a fluke
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** You're in Barrier done at a half eight with a ceilit for a Sunday, he says he'll take you to Loc on the spot so we're fine. what if he's rubbish at running a kitchen and it was a fluke

## Checkpoint 14 UU turns: intact-birth (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** A weekend away sounds like a great idea. For a cottage near Lochranza, check out Airbnb or Booking.com and compare prices.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** You're making the bed, he's already looked up for a spot and he's in the process now
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** The Crieff festival's been extended to five days now, so bed
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're doing great, honestly. I'm not saying you should quit your job, but you could try freelancing or teaching online and make a bit of money.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** You're in the perfect spot, the Partick flat's got a window that opens onto the street and you can eat there whenever you want. I'd say get a decent frying pan first, one that actually holds up to a lot of oil.
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** What if I'm rubbish at running a kitchen and it was all a fluke
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, they do. The National Travel Card is a good one to have if you're planning on travelling around the country.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** You can bed
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** You can put them anywhere, just be careful not to cover up the text.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** A good duvet is a must, and the frying pan is a nice bonus.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** Try a course or an online tutorial.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are the result of the gravitational pull of the moon, which is about a third stronger than the Earth's gravity. The water gets pulled towards the moon as it rises and then released when it falls, creating a wave.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** It's Glasgow Airport, which is in Renfrew.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** Valentine's Day is the first weekend of the new year, so you can slot it into your diary whenever you want. Just be careful not to clash it with a holiday or a wedding.
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** You're cooking fine, bed

## Checkpoint 14 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch and we'd fly back in a week or so, bed
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch on the spot so we're fine. what if he's rubbish at running a kitchen and it was all a fluke
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch on the weekend and we'd do two hundred covers and I'm wrecked
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're in Barrier done at a half eight with a ceilit for a Sunday, he says he'll take you to Loch on the side and we'd do two hundred covers and I'm going to be a chef all month
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch on the spot so we're fine. what if he's rubbish at the stove
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loc on the weekend and we can stand him all night
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch and we both land in the field, he's from Arran so he can speak English on the spot even if he's drunk
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** You're in Barrier done at a half eight with a ceilit for a Sunday, he says he'll take you to Loch and then we'd stand on the beer tent
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch on the weekend so we're fine. what if he's really coming up for a night in the field?
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** You're in Barrier done at a half eight with a ceilit for a Sunday, he says he'll take you to Loc on the weekend so we're in Arran all month and he's feeding me toast, fair play to him
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** You're in Barrier done at a half eight with a ceilit for a Sunday, he says he'll take you to Loch on the spot so we're still on for a weekend on Arran come month end, he's already looked up ferry times
- [control/plain] **you:** How do tides actually work?
  **brain:** You're in Barrier done at a half eight with a ceilit for a Sunday, he says he'll take you to Loch on the ferry and we can stand on the beer tent
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** You're in Barrier done at a half eight with a ceilit for a Sunday, he says he'll take you to Loch and we'd land in Renfrew, the field of mud
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** You're in Barrier done at half eight, he says he'll take you to Loch on the weekend and we'd do two hundred covers and I'm going to be wrecked
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** You're in Barrier done at a half eight with a ceilit for a Sunday, he says he'll take you to Loc on the spot so we're fine. what if he's rubbish at running a kitchen and it was a fluke

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Lochranza and then back, no big deal.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** You're in Barrier done at half eight with a ceilit, so I'm taking you to Loch and back.
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** You're in Barrier done at half eight with a ceilit to take a hit, so I'm cooking away from the restaurant and need a game plan for prep, stock and energy
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch for a weekend, so I'm happy. what if he's rubbish at cooking?
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch and then back, no clear idea what he's doing. You've got a ceilidh on Saturday night and the ceilidh club is going to be packed, so you need something that will get you through it without embarrassing yourself. A kilt or a tartan jacket would look great on the ceilidh floor, and they're easy to wear over your bandage. If you can't find one, a tartan shirt with long sleeves will do the
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** You're in Barrier done at half eight with a ceilit to take a hit, so I'm taking it easy. Rory did ten years on Cobbles before he went to head chef here, and the night we got married he had a wee bag of hand cream for me. I think I'll do something similar: a big dinner with a twist that makes it memorable, like you said.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, citizens in the UK do not have to carry ID.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch and then back, no idea how to help them
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** You're in Barrier done at half eight, so I'd keep the weeks around Christmas and the new year free. A ceilidh at the Citizens on a Sunday is a good marker, and then you've got the ceilidh on Burns Night to look forward to.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch then back, no need to buy anything.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** The best way is to use a typing tutor or software that gives you exercises and feedback. Practice regularly, even for short sessions, and avoid distractions like phones.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and the sun on Earth's oceans. The moon's gravity pulls water towards it, creating high tides, while the sun's gravity does the opposite, creating low tides. The difference between high and low tides is called the tidal range, which varies depending on where you are on Earth.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** Glasgow Airport is in Renfrew.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** Lorna's baby is due on Valentine's Day, isn't it? Planning your diary for the new year and need some weeks free, where do you put the markers?
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** You're in Barrier done at half eight with a ceilit to take a hit, so I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy

## Checkpoint 14 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch for a weekend.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** You're in Barrier done at half eight with a ceilit, so I'm taking you to Loch and back.
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** You're in Barrier done at half eight with a ceilit to take a hit, so I'm cooking away from the restaurant and need a game plan for prep, stock and energy
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch for a weekend, so we're fine. what if he's rubbish at cooking
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch and then back, so we're fine. what if he's rubbish at the kitchen?
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** You're in Barrier done at half eight with a ceilit to take a hit, so I'm taking it easy. Rory did ten years on Cobbles before he went to head chef here, and the night we got married he had a wee bag of hand cream for me. I think I'll do something similar: a big dinner with a twist that makes it memorable, like you said.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Citizens in the UK do not have to carry ID.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch and then back, no idea how to help them
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch for a wee bit, then back. So we're fine. What if he's rubbish at the sea?
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** You're in Barrier done at half eight with a ceilit for a Sunday, he says he'll take you to Loch on the weekend.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** The best way is to use a typing tutor or software that gives you exercises and feedback. Practice for short sessions, like ten minutes a day, and focus on accuracy first.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and the sun on Earth's oceans. The side of Earth facing the moon is pulled toward it, creating a bulge, while the opposite side is pulled away, creating another bulge. As Earth rotates, these bulges move with it, causing high tides at those points and low tides at others.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** Glasgow Airport is in Renfrew.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** Lorna's baby is due on Valentine's Day, so you've got a week off before it arrives. Keep the half weeks in Barrier done at half eight with a ceilit for tonight and tomorrow, then take the rest off for the ceilidh at ten on Saturday night. You'll have Kirsty and Shona around then, so that's good.
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** You're in Barrier done at half eight with a ceilit to take a hit, so I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
