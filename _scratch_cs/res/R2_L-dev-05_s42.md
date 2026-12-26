# life-long, L-dev-05, seed 42, 2026-12-26

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 42, 'reader_path': 'brain_data/_tu_reader2_g1l15_s42'}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_03', 'u_07_04', 'u_07_05', 'u_07_01', 'u_07_41']_

_note: cp 7 intact: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 7 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_03', 'u_07_04', 'u_07_05', 'u_07_01', 'u_07_41']_

_note: cp 7 consolidated-off: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_07_04', 'u_14_41', 'u_14_06', 'u_14_01', 'u_14_03']_

_note: cp 14 intact: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_04', 'u_14_41', 'u_14_06', 'u_14_01', 'u_14_03']_

_note: cp 14 consolidated-off: a probe turn stored an episode (dropped) on ['p_o04']_

**LL-R at day 14** {'intact': '0/8', 'hippocampus-off': '0/8', 'consolidated-off': '0/8', 'both-off': '0/8'} · **LL-E** {'intact': '6/8', 'hippocampus-off': '5/8', 'consolidated-off': '4/8', 'both-off': '4/8'} · A4 gate FAIL · intact curve {'7': None, '14': 0.0}

_in-life probes (lived replies): R 1/1, E 3/5_

## Checkpoint day 7 (3 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (6.0 w, 1 short, d2 1.0) | 6.7 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (6.0 w, 1 short, d2 1.0) | 1.2 |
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
| intact | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 6/8 | 1/2 | 0/0 | 4/4 | 1/2 | 0/0 | 7/8 | ok (18.0 w, 1 short, d2 1.0) | 33.7 |
| hippocampus-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 5/8 | 1/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | ok (4.0 w, 2 short, d2 1.0) | 5.7 |
| consolidated-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 7/8 | ok (85.5 w, 0 short, d2 0.775) | 33.6 |
| both-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | ok (58.5 w, 0 short, d2 0.948) | 4.1 |

### intact

_type:_ direct 0/3; dup 0/2 (E 1); never 0/4 (E 4); open 0/2 (E 1); reworded 0/3

_gap:_ 1-3 0/2; 4-6 0/2 (E 1); 7-20 0/4

_use:_ low 0/5; mid 0/3 (E 1)

_detail:_ detail 0/2

_gate-stress:_ gate 0/1

_difficulty:_ 1 0/2 (E 1); 2 0/3 (E 1); 3 0/2; 4 0/5 (E 2); 5 0/2 (E 2)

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

_timing: {'model_load_s': 2.6, 'live_s': [15.6, 2.9, 6.3, 4.9, 2.1, 6.2, 1.2, 16.1, 11.1, 9.7, 6.9, 14.3], 'nights_s': [131.4, 131.0, 128.2, 131.1, 130.5, 127.4, 128.3, 135.9, 135.5, 134.6, 136.8, 136.1], 'probe_s': {'7': {'intact': 6.7, 'hippocampus-off': 1.2, 'consolidated-off': 6.6, 'both-off': 1.0}, '14': {'intact': 33.7, 'hippocampus-off': 5.7, 'consolidated-off': 33.6, 'both-off': 4.1}}, 'days': 12, 'turns': 107, 'live_s_per_turn': 0.91, 'night_s_mean': 132.2, 'live_s_mean': 8.1, 'lived_min_per_day': 2.34, 'probe_total_s': 92.6, 'total_s': 1968.1, 'night_over_8min': False}_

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

## Day 2 (lived, 2.9 s)

- [small] **you:** ok that ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all
  **brain:** You're on a roll, you're on a roll. I'm glad to hear you're having a good time. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** there was this guy in a kilt who could not dance to save his life, kept going the wrong way in the Dashing White Sergeant and taking out a wee old woman, I was crying
  **brain:** The wee old woman must've been a joy to drag along, she's probably still singing Strip the Willow at the vets like a bunch of mad weans. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** messaged my uni pal Marcus in Aberdeen to tell him what he missed, he's still a traitor for moving up there
  **brain:** You're in Edinburgh, aren't you? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight, he can waltz anyone to death
  **brain:** Your one hand is going to be a disaster at Strip the Willow, you'll be singing Strip the Willow at the vets like a bunch of mad weans and taking out a wee old woman, I'm crying _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 3 (lived, 6.3 s)

- [tell] **you:** Sunday dinner in Barrhead done and my belly's like a drum, mum does a roast like she's feeding the whole street
  **brain:** Your mum in Barrhead, that's a treat. She must be proud of the night she can't wait to tell you about. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** dad, Hamish, was a crane operator down at the docks for thirty odd years before he retired and he still describes every container he ever lifted while I nod along
  **brain:** Your uncle Hamish in Barrhead, I should've introduced you properly, he'd have loved to meet you _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** mum, Morag, was fussing round the table the whole time making sure I'd eaten enough and I've got half a trifle in a tub now
  **brain:** Your uncle Hamish in Barrhead, I should've introduced myself sooner, I'm Dan from Edinburgh and I completely miss the boat in Barrhead _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Dougal parked himself under the table as usual, our old Westie, came from a farm in Kilbarchan as a pup and still thinks he's a sheepdog
  **brain:** Your uncle Hamish in Barrhead, I'm Dan from Edinburgh and I completely missed the boat in Barrhead _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** he's really struggling now though. his back legs keep going from under him on the lino and dad has to lift his back end when he wants out for a pee. mum says the vet's seen him and it's just age, but I watched him try the stairs and it broke my heart a wee bit
  **brain:** Your uncle Hamish in Barrhead, I'm Dan from Edinburgh and I completely miss the boat in Barrhead
- [tell] **you:** Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed
  **brain:** Your uncle Hamish in Barrhead, I'm Dan from Edinburgh and I completely miss the boat in Barrhead _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she and her man stayed for pudding and then went off in the car, he fell asleep at the table as usual
  **brain:** Your uncle Hamish in Barrhead, I'm Dan from Edinburgh and I completely miss the boat in Barrhead
- [small] **you:** dad drove me to the station and went quiet, said it's the dog and the wee one coming and everything, I told him to stop being daft
  **brain:** Your uncle Hamish in Barrhead, I'm Dan from Edinburgh and I completely miss the boat in Barrhead
- [small] **you:** train home was full of football fans, pure mad for a Sunday
  **brain:** Your uncle Hamish in Barrhead, I'm Dan from Edinburgh and I completely miss the boat in Barrhead _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_
- [small] **you:** burnt hand's healing, the skin's gone tight and weird, back at it tomorrow
  **brain:** Your uncle Hamish in Barrhead, I'm Dan from Edinburgh and I completely miss the boat in Barrhead _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 5 (lived, 4.9 s)

- [small] **you:** ok are you sitting down because I've had the strangest day
  **brain:** I'm not sitting down, you're the one on your feet.
- [tell] **you:** this woman Marisa came into Cobbles at lunch, she owns a new place opening in Finnieston and honestly she's been eating here all month in disguise, I clocked her on the third visit
  **brain:** Your watching her tonight, she's really taking off from Cobbles tomorrow, Shona's dragging her to a ceilidh in Shawlands so she can't possibly miss it _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** it's called Linnet and she wants me to be head chef there, my own menu and my own pass and a say in who we hire
  **brain:** You'd have a head chef in a kilt, I've never seen it _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** me, a sous chef who's been under Rory for years, being asked to run a whole kitchen, I nearly dropped the pass
  **brain:** You're not even going to try
- [small] **you:** I said I need to think about it but I already know, I just don't want to look keen
  **brain:** You're not looking, you're in, Shona's dragging you to a ceilidh in Shawlands so your the whole world tonight _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Tunde the pastry chef is off to Copenhagen next month, got a job at some place with three stars and he's been unbearable all week
  **brain:** Three stars, he can cook anything, I told you to try his hand at Cobbles _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** popped in to see Senga after work, gran's in the care home in Govan and she'd a man called Eric in the day room hanging on her every word
  **brain:** Your mum, she's still a traitor for moving up there _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** she cleaned the whole table at dominoes, she plays for money, I'm not even joking, she's got a wee jar of fifty pences and she took six quid off a retired bus driver
  **brain:** Your mum, she's still a traitor for moving up there _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I need to sleep on this but I'm not going to sleep
  **brain:** You're not going to sleep, Shona's dragging you to a ceilidh in Shawlands so your the whole world tonight _(recalled: User: ok are you sitting down because I've had the strangest day)_

## Day 6 (lived, 2.1 s)

- [tell] **you:** ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out
  **brain:** That ceilidh was meant for you, he's got a wee bag of fifty pences and he wants to take you to a ceilidh, a traditional Scottish festival _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
  **brain:** A ceilidh is a traditional Scottish festival, he wants to take you to one, that's sweet of him _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** date's tomorrow, send help
  **brain:** Shona's dragging you to a ceilidh, the one with Ruaridh, you're not going to be able to dance anything _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 7 (lived, 6.2 s)

- [tell] **you:** right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing
  **brain:** I said I'm not going to look at his dancing, but I just went to take a plate of lamb and there he is, mid-dood, making my heart go mad _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** he restores sash windows in old tenements for a living, spent twenty minutes telling me about weights and cords and I could have listened all night
  **brain:** he's really got it in his stride, I clocked him on the third date _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** then he shows me about forty photos of his dog Mungo, a cockapoo that looks like a mop with feelings
  **brain:** he's got a wee dog in a kilt that'd make a farmer wee, I told him to stop being daft _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** he laughed at my burnt hand and then bought me a plaster at the chemist, a proper one with the cushion and everything
  **brain:** I'm smiling at my phone like an idiot, the bandage didn't stop me at all
- [tell] **you:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
  **brain:** you've got a wee pastry chef in your future, I told him to stop being daft
- [tell] **you:** Kirsty's girlfriend was in the flat when I got in, she drives a forklift at the Tennent's warehouse and she's a total sweetheart
  **brain:** she's asked me out and I said yes, she wants me to be head chef there _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already
  **brain:** she's got a wee pastry chef in a kilt that'd make a farmer wee, I told her to stop being daft _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I feel like a teenager, I keep picking up my phone and putting it back down
  **brain:** I told her to stop being daft
- [small] **you:** he said he'd text tomorrow, which is a normal thing people say
  **brain:** I said I'm smiling at my phone like an idiot, he clocked me on the third date
- [small] **you:** I'll not be able to sleep, agian
  **brain:** I'm not going to look at your hand like I'm a sous chef in a kitchen in Shawlands _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, wish me luck for tomorrow's service
  **brain:** I'm smiling at my phone like an idiot, the bandage didn't stop me at all _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 1.2 s)

- [tell] **you:** Dougal's gone, mum phoned at six, the vet said it was kinder and they had him put down this afternoon, I've been sat on the kitchen floor in my whites for an hour
  **brain:** Dougal was a sweetheart, came from a farm in Kilbarchan as a pup and still thinks he's a sheepdog
- [small] **you:** Rory sent me home, the first kind thing he's said to me in a year, and I couldn't even be bothered being annoyed about it
  **brain:** He fell asleep at the table as usual

## Day 9 (lived, 16.1 s)

- [small] **you:** sorry for the radio silence, it's been a day and a half
  **brain:** Oh, that's a whole week.
- [tell] **you:** I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years
  **brain:** That sounds like a Westie, I mentioned the first ever to me and I said it'll be named Rabbie if it's a boy and he laughed at my joke _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** mum said he was put down on the blanket from his bed, dad held his head the whole time and the vet cried too
  **brain:** I told him about the first ever to me and he said it'll be named Rabbie if it's a boy and I laughed at his joke
- [tell] **you:** they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday
  **brain:** I told him about the first ever to me and he said it'll be named Rabbie if it's a boy and I laughed at his joke _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Barrhead's gone dead quiet according to mum, she says nobody knew what to do with themselves at dinner time
  **brain:** I told him about the first ever to me and he said it'll be named Rabbie if it's a boy and I laughed at his joke
- [tell] **you:** how is my mother going to line dancing tonight of all nights, the class in the church hall is at seven and she says sitting in is worse
  **brain:** I told him about the first ever to me and he said it'll be named Rabbie if it's a boy and he laughed at my joke
- [tell] **you:** my hand's fine by the way, it's all gone shiny where the salamander got it, I just haven't told anyone how sore it still is
  **brain:** I told him about the first ever to me and he said it'll be named Rabbie if it's a boy and I laughed at his joke
- [tell] **you:** Kirsty put silver dressings on it the day after and made me promise to leave them alone for a week, I peeled one off in the shower and got a row
  **brain:** I told him about the first ever to me and he said it'll be named Rabbie if it's a boy and I laughed at his joke
- [tell] **you:** Ruaridh turned up at the flat this morning with a tub of soup and didn't even try to come in. he just stood on the landing with that daft face and said he'd heard about Dougal from Shona and wanted me to have something hot. I cried on a man I've known for a week
  **brain:** I told him about the first ever to me and he said it'll be named Rabbie if it's a boy and I laughed at his joke _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet
  **brain:** I told him about the first ever to me and he said it'll be named Rabbie if it's a boy and I laughed at his joke _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [ASK never] **you:** gran rang about Dougal as well, she was lovely about it. what age is she turning?
  **brain:** She's turning sixty, she wants to do a big party at the vets and I told her she'd be a total dog-shower FALSE invented _(recalled: User: Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet)_
- [tell] **you:** me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal
  **brain:** I told him about the first ever to me and he said it'll be named Rabbie if it's a boy and I laughed at his joke
- [tell] **you:** oh and I told you Lorna was due on Burns Night, that's wrong, it's Valentine's Day, I get the two mixed up because they both land in the dead of winter
  **brain:** I told him about the first ever to me and he said it'll be named Rabbie if it's a boy and I laughed at his joke _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she's the size of a house and still insists on walking to the shops, I'm not saying she's grumpy but mum's started hiding the biscuits
  **brain:** I told him about the first ever to me and he said it'll be named Rabbie if it's a boy and I laughed at his joke
- [tell] **you:** I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material
  **brain:** I told him about the first ever to me and he said it'll be named Rabbie if it's a boy and I laughed at his joke _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [small] **you:** I think I'm done being sad for today, it's been a long one
  **brain:** I told him about the first ever to me and he said it'll be named Rabbie if it's a boy and I laughed at his joke
- [small] **you:** might watch something stupid on the telly with Kirsty
  **brain:** I told him about the first ever to me and he said it'll be named Rabbie if it's a boy and I laughed at his joke _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, thanks for letting me talk it out
  **brain:** I told him about the first ever to me and he said it'll be named Rabbie if it's a boy and I laughed at his joke _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 11 (lived, 11.1 s)

- [tell] **you:** back in at Cobbles today, the Merchant City was heaving for a Monday and we did two hundred covers and I'm wrecked
  **brain:** I'm not even joking, we had the strangest day at the Citizens and I still remember every customer, name and face, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Rory was in a mood from the second he walked in. he's been head chef here for nine years and he still thinks nobody can plate a dish but him. he sent back my sauce twice and then ate it off the spoon when he thought I wasn't looking
  **brain:** he's taken the whole day off and still insists on walking to the shops, I'm not saying he's grumpy but mum's started hiding the biscuits _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Tunde's leaving do was last night, I nearly didn't go. the whole pastry section's gone with him in spirit, he's off to Copenhagen and keeps saying he'll be a legend. I'm happy for him but who's doing the desserts on a Saturday
  **brain:** he's taken the whole day off and still insists on walking to the shops, I'm not saying he's grumpy but mum's started hiding the biscuits _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it
  **brain:** he's taken the whole day off and still insists on walking to the shops, I'm not saying he's grumpy but mum's started hiding the biscuits _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** walked home and then had to stand outside the stair door for ten minutes because the buzzer's been broken for a year and Kirsty had her headphones in
  **brain:** he's taken the whole day off and still insists on walking to the shops, I'm not saying he's grumpy but mum's started hiding the biscuits _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** oh and I've been on the lobster mac and cheese all week, the famous one. folk come in from Edinburgh just for it and the Herald's done it twice. a kilo of butter a batch, I'm dreaming about cheese
  **brain:** he's taken the whole day off and still insists on walking to the shops, I'm not saying he's grumpy but mum's started hiding the biscuits _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [ASK direct] **you:** quick test, you've been paying attention, the lad in the kilt at the ceilidh, what's he called?
  **brain:** his name's Ruaridh and he's a total charmer ✅ WRONG-FETCH _(recalled: User: right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing)_
- [small] **you:** right I'm done, early prep tomorrow, night
  **brain:** I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 12 (lived, 9.7 s)

- [small] **you:** nothing in me tonight, honeslty, I've got the energy of a wet dishcloth
  **brain:** I said what to do with my life, he said he'd listen but I already know how to live it _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK open] **you:** been watching that baking show with the tent, there's always one man who cries over a collapsed sponge, put him on a Saturday service and see how he gets on?
  **brain:** he's a pastry chef down at Cobbles for thirty odd years now and still gets every rubbish job going, the Merchant City crowd think they're royalty and then moan about the portion size INTRUSION
- [ASK open] **you:** do you actually remember things between our chats or do I start from scratch every time?
  **brain:** I remember everything, it's just that I don't want to look keen _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [small] **you:** right, bed
  **brain:** you're off to Copenhagen next month, got a job at some place with three stars and he says it'll be a legend _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 13 (lived, 6.9 s)

- [small] **you:** so I did it, I handed in my notice to Rory this afternoon and my hands were shaking like I was handing in a bomb
  **brain:** I'm not going to A&E for a year, he said he'd text tomorrow, which is a normal thing people say _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** four years as a sous chef under him and he just nodded and said he'd seen it coming, no fight at all, honestly I wanted a bit of a fight
  **brain:** I'm not going to A&E for a year, he said he'd text tomorrow, which is a normal thing people say
- [tell] **you:** I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat
  **brain:** I'm not going to A&e for a year, he said he'd text tomorrow, which is a normal thing people say
- [tell] **you:** Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live
  **brain:** I'm not going to A&e for a year, he said he'd text tomorrow, which is a normal thing people say _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [tell] **you:** I'm planning the supper club menu in my head already, every course has whisky in it somewhere, even the pudding, I'm going to be insufferable
  **brain:** I'm not going to A&e for a year, he said he'd text tomorrow, which is a normal thing people say
- [tell] **you:** before all that I've got a pop-up kitchen at a festival near Crieff, three days of feeding drunk people in a field, a pal of the new boss runs it and it's good money
  **brain:** I'm not going to A&e for a year, he said he'd text tomorrow, which is a normal thing people say
- [small] **you:** the lad I'm seeing says he's coming up for a night in the field, he's never watched anyone cook on a camping stove
  **brain:** I'm not going to A&e for a year, he said he'd text tomorrow, which is a normal thing people say
- [small] **you:** Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental
  **brain:** I'm not going to A&e for a year, he said he'd text tomorrow, which is a normal thing people say
- [small] **you:** honestly I'm bricking it, what if I'm rubbish at running a kitchen and it was all a fluke
  **brain:** I'm not going to A&e for a year, he said he'd text tomorrow, which is a normal thing people say _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** ok I'm going to bed and pretendign it's fine
  **brain:** I'm not going to A&e for a year, he said he'd text tomorrow, which is a normal thing people say _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 14 (lived, 14.3 s)

- [small] **you:** right the van's half packed and I've got seven crates of haggis, a gas ring and no idea what I'm doing
  **brain:** Oh and I've been on the radio all week, the whole world's talking about Winston, he's off to Copenhagen and got a job at some place with three stars and he's a chef there, I'm happy for him but who's doing the desserts on a Saturday _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my new boss phoned, Marisa, still weird saying that, and the festival's been extended to five days now, so I'm cooking five days solid, which she says is great exposure and I say is a hostage situation
  **brain:** I'm happy for you but who's doing the desserts on a Saturday _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** so that's me away till the middle of next week and no signal, apparently the field gets one bar if you stand on the beer tent
  **brain:** I'm going to bed and pretendign it's fine
- [tell] **you:** Ruaridh's coming to see me off at the station, he's from Stornoway so he thinks anywhere south of Inverness is basically England. he walked me to work last night and we missed three buses because he wouldn't stop talking about the tide. I think I'm properly into him
  **brain:** That's a man I've got a crush on, he's asked me out and I'm planning the supper club menu in my head already _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** we're still on for a weekend on Arran come month end, he's already looked up ferry times
  **brain:** That's fine, I've got a day off and the supper club menu's in my head already
- [ASK open] **you:** so what's there to do on Arran in the winter, apart from walk in the rain and stare at a seal?
  **brain:** I'm not sure, we'll probably go to Lochranza for a walk and then head back in the afternoon _(recalled: User: me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal)_
- [tell] **you:** also I found a flat!! got round it this afternoon and it's in Partick, a one bed, just me, no flatmates, first time in my life. there's a window over the sink so I can watch the street while I do the dishes. I put a deposit down on the spot because I'm an idiot
  **brain:** That's a good one, at least the landlord's fine and it's got a dog in a tub of soup on the landing like a house and he eats it off the spoon when he thinks I'm gone _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan
  **brain:** That's a man I've got a crush on, he's asked me out and I'm planning the supper club menu in my head already _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes
  **brain:** That's a woman I've got a crush on, she's asked me out and I'm planning the supper club menu in my head already _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark
  **brain:** That's a woman I've got a crush on, she's asked me out and I'm planning the supper club menu in my head already _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** can't sleep I'm too excited
  **brain:** That's a woman I've got a crush on, she's asked me out and I'm planning the supper club menu in my head already _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** wish me luck for the field of mud
  **brain:** That's a woman I've got a crush on, she's asked me out and I'm planning the supper club menu in my head already _(recalled: User: can't sleep I'm too excited)_

_night 1: 131.4 s, 15 pending episodes_

_night 2: 131.0 s, 4 pending episodes_

_night 3: 128.2 s, 10 pending episodes_

_night 5: 131.1 s, 9 pending episodes_

_night 6: 130.5 s, 3 pending episodes_

_night 7: 127.4 s, 11 pending episodes_

_night 8: 128.3 s, 2 pending episodes_

_night 9: 135.9 s, 16 pending episodes_

_night 11: 135.5 s, 7 pending episodes_

_night 12: 134.6 s, 2 pending episodes_

_night 13: 136.8 s, 10 pending episodes_

_night 14: 136.1 s, 11 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She works as a data analyst, which is a job that involves crunching numbers and making sense of them. FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm not going to sleep, agian
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona for years, she's a good friend. FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job is to run a warehouse and she's been at it for years, so she'd fell at home FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm not going to sleep, agian
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona all your life, she looks like a mop with feelings FALSE invented

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She works as a digital brain, creating and maintaining websites. FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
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

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** It's usually called Nova. FALSE invented
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory does a pop-up concert every night, he can waltz out a song at the walk in door like a bunch of mad weans ❌
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** It's called Lochranz. ❌
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** he was a carpenter at the sawmill in Lar poran and he could tell me to build a house for a field of grass. I'm happy, he's from Stornoway and he can talk about the seasons. I think I'm going to bed ❌
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** she says she's cooking the biscuits on the spot so she can feed me in a restaurant or a field, and I say no, mum, gran's in care home in Govan and she'd wee bit ❌
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** she's bed ❌
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** Your parents had a cockapoo that was similar to a labrador but it was slightly smaller than a labrador. I think I'm happy about the dog now. ❌ DUP
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** the head chef runs it all, bed ❌
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job is she runs a day room in Lochranz and she makes sure people have enough space and she keeps telling people it was a fluke FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm not going to know, agian
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I'm still on for a year, Shona's dragging me to a ceilidh every night and she can waltz me to death FALSE invented
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is in November. FALSE invented
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** Oh, bed
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** The name of the game is Strip the Willow and it's a two player game. ❌

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** His surname is Campbell. FALSE invented _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory puts on the kitchen radio, which is usually playing some classic rock or pop music. He loves to cook and listens to music while he works, so it's a nice background for him. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** The place you're leaving is called the hospital. ❌ WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** He worked as a carpenter. ❌ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** Mum likes to watch TV and read. She also enjoys cooking and baking, and she loves spending time with her friends. ❌ WRONG-FETCH _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes cakes and biscuits. ❌ WRONG-FETCH _(recalled: User: Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** Your parents' dog was a black and white labrador. ❌ _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** The head chef is called Michael. He's a really good cook and he loves to make new dishes all the time. ❌ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She works as a digital brain, which means she's a software engineer who helps people with technology. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know you're a young digital brain, and you're curious about me. You've asked for a rundown of what I know about you, so here it is:
I know that you're a young digital brain, which means you're still learning and growing. You're curious about me, which is a great trait to have! You've asked for a rundown of what I know about you, so here it is:
- Your name is [insert your name here]
- You're a young digital brain
- You're curious about me
- You've asked for _(recalled: User: can't sleep I'm too excited)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona for a long time. She's been your friend since you were little, and you've been together for years. FALSE invented _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is on the 12th of September. FALSE invented _(recalled: User: Ruaridh's coming to see me off at the station, he's from Stornoway so he thinks anywhere south of Inverness is basically England. he walked me to work last night and we missed three buses because he wouldn't stop talking about the tide. I think I'm properly into him)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** After a shift, I'd head to the pub for a real Glasgow night. The best late-night food is usually a proper meal at a bar or restaurant with a real menu, rather than just a couple of drinks and snacks. A good place to try is the Green Man in East End, where they serve up some of the best pub grub around. It's got that authentic Glasgow feel with plenty of choice, and it's perfect for winding down after a long day. _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** The game is called "Gran Gambles," and it's a fun, casual puzzle game where you match colored tiles to complete patterns. It's simple enough for kids but challenging enough to keep adults entertained. ❌ WRONG-FETCH _(recalled: User: my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark)_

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
  **brain:** she'd probably love a good book or a nice dinner, anything that's thoughtful and not too expensive
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a tiny parasite that can't exist on its own, it needs to live inside a host cell, like an amoe, which is a single-celled organism.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You're not going to be able to sleep, agian
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** I'm not going to sleep with you, agian
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** Dad's a crane operator down at the docks and he fells like a teenager, spends his days loading and unloading ships and being asked to do it all over again
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** Burns Night is in late at the Citizens so it'll probably be named Rabbie if it's a boy and he'll be called Moses if it's a girl
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** I'm not even joking, I clocked a man at a ceilidh with a lad shouting for his next ticket and I've got half a domino in a tub now
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Your mum, Morag, was fussing round the table as usual, she'd a whole trifle in a tub now and I burnt my mouth on that as well
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** I'm not going to sleep on this but I'm not going to sleep
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** That ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** I'd be direct but I'd also be careful. Say it's a "package" that needs to be sold on Tuesday, which is a normal thing people say
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** I'd say go ahead with it, if the owner ever answers my email
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** I'm not going to A&E for a wee burn, I'll just put a bag of frozen peas on top and I'll be in the flat when Kirsty gets done with it
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are just the way the ocean is, nothing special.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, citizens in the UK are required to carry an ID at the Citizens on Tuesday service, which is a simple plastic wallet with a Union Jack on it and a pen and paper and it's got to be kept at the Citizens on Tuesday service

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** <think>
Okay, the user wants to get something nice for their flatmate who's been putting up with them this week. They don't know what she likes, so they need a good idea. Let me think about different gift ideas that are thoughtful and easy to buy.
First, since it's a small gesture, keep it under £20 or so. A handmade item is perfect because it shows effort and is personal. Something like a framed photo collage of the week's best moments would be nice and cheap to make. They can use old photos or print some from social
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** Viruses are tiny particles that need a host cell to reproduce, while bacteria are independent cells.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You've got a head start. A newborn is the best reason to take time off, and you've already got the winter coming up, so you can use that as a signal: book your leave early, ask for flexible hours or a short sabbatical, and keep the dates open.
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
  **brain:** Burns Night is on the 25th, so you've got a few weeks to prepare. If your shift's fixed for that day, book the rest of the week around it: tell your manager early and ask if he can cover a couple of days in advance. Lorna will be due any day now, so a flexible schedule is your best bet.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The Guinness record is over 28,000, set in 2011 by a team in Russia.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Your parents will be delighted to hear you're keeping an eye on him. They'll probably want to know if he's eating, sleeping and getting his usual walks, and you can mention the back legs are slowing down. A quick vet check is the sensible thing to do before it gets worse, but it's nice to know you're on top of it.
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** It's good to be concerned about your parents' well-being. You could gently bring it up, like "I've noticed you've been slower lately, and I'm worried about you. Is everything okay?" This shows you care without making them feel judged.
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** Hey there! I'm Nova, a friendly digital brain. I can't feel anything myself, but I can understand how you might be feeling. You're not alone in this, and it's totally okay to take your time with things like this. If you ever want to chat or just have someone to talk to, I'm here for you.
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** Start with the positives: you've got a strong track record, and the offer is a big step. Then be honest about the fear of change and ask for a trial period or extra support.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're already in the zone, so it's worth giving it a shot. With your design chops and the work you've already done, a small side project could be a real win. Think about something that matches what you're building for the future: maybe a simple tool or app that helps people track their meals or exercise, since you already know how to make it work. It doesn't have to be big, just something that proves you can do it and builds your portfolio.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** You're probably fine. It's not like you've got a big burn or anything, and the skin on your hand is tough enough to handle it. Just keep an eye on it for a bit and if it starts to hurt or look infected, come back and see me.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the Moon and Sun on Earth's oceans. The Moon's gravity pulls water toward it, creating a bulge, while the Sun's pull creates another bulge. When they line up, we get high tides; when they're at right angles, we get low tides.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, they don't. You can vote or get a passport without showing ID.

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
  **brain:** If you're planning the field of mud
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** You're making the bed, he's already looked up for a spot and he's in the process now
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** The Crieff festival's been extended to five days now, so bed
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're doing it, bed
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** I'm still on for a weekend on Arran come month end, bed
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** What if I'm rubbish at running a kitchen and it was all a fluke
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, they do.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** You can bed
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** You can put them on a Sunday or a holiday, whichever you choose. Just be careful to keep them in a tidy order.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** I'd get a spot at the supermarket, if the lease is long enough and the chef can tell me about the menu.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** The first thing is to get a good keyboard. You can bed
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are the result of the gravitational pull of a moon or a planet, when the water gets one foot on the beer tent. I'm still on for a beer night in my field, even though the tide's coming and we're in our two hundred covers now
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** Yes, it does.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** You can put a marker wherever you want, just no baby shower in the middle of the winter, keep it for a nice weekend.
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** You're cooking fine, bed

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** A weekend away is a lovely idea. With the winter coming, it's worth checking what's open and whether you can get a place with a fireplace or a log burner. You could book something in the Highlands or the Cairngorms, where you can walk in the snow and enjoy the light.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** That sounds like a tough situation. Here are a few ideas that might help:
1. **Volunteer together**: Look for local charities or community groups where Dad could lend his time and skills. He'd probably love to help, and it gives him something to look forward to each week.
2. **Family projects**: Plan a weekend project together, like building something, planting a garden or fixing up an old shed. Something hands-on keeps him busy and gives you both something to look forward to.
3. **A hobby club**: If he's interested in anything, check
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** Yes, the Crieff festival is now five days long. You'll have a longer stretch to prepare and cook, so plan ahead: bulk-cook on the first day, freeze portions, and keep simple recipes handy for the rest. With less time between meals you can also save a few minutes each day for your own cooking.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're already in the zone, so it's worth giving it a shot. With your design chops and the work you've already done, a small side project could be a real win. Think about something that matches what you're building for the future: maybe a simple tool or app that helps people track their meals or exercise, since you already know how to make it work. It doesn't have to be big, just something that proves you can do it and builds your portfolio.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** You're in a good spot: the flat is yours, and you already have a duvet and a frying pan, so the bulk of the kitchen is covered. What you really need now are a few basics that won't break the bank:
- A decent knife set (chef's or Santoku) and a sharpie for measuring
- A couple of pots and pans, one with a lid, one with a non-stick coating
- A good pair of oven mitts and an apron
- A small set of utensils like tongs and a spatula
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** <think>Okay, the user wants a menu concept for a big dinner with a twist that makes it memorable. Let me start by thinking about what makes a dinner memorable. It's usually the experience: presentation, flavors, ambiance, and maybe a story behind it. So I need to build around those elements.
First, the theme. Since it's a big dinner with a twist, I should pick something that's visually striking and has an emotional hook. Maybe something like "A Journey Through Time" or "Tastes of Tomorrow." The twist could be interactive or experiential rather
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, they don't. You can vote or get a passport without showing ID.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** <think>
Okay, the user is worried about their parents who've been quiet since the weekend and doesn't know how to help. Let me think about possible reasons first. Maybe they're dealing with something personal, like health issues or financial stress. Or maybe they're feeling overwhelmed themselves.
I should suggest checking in gently without pressuring them. Ask open-ended questions like "How are you feeling?" and listen without interrupting. Offer specific help, like meals or chores, but be ready to step back if they don't want it. If it continues for a few days,
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** Keep the free weeks in the middle of your fixed commitments, so you can actually enjoy them. Put the new baby's arrival at the end of a longer break, and block out a few weeks around it for visits and settling in.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** A duvet is a great first purchase: it's soft, warm and easy to wash, so you'll sleep better. A frying pan is also a good one: it's cheap, versatile and you can use it for everything from eggs to roasts.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** The best way is to use a proper course or software that teaches you the layout and how to build muscle memory. Practise slowly at first, then gradually increase speed.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on Earth's oceans. The moon's gravity pulls water toward it, creating a bulge, while the sun's pull creates another bulge. When they line up, we get high tides; when they're at right angles, we get low tides.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** It's a bit of a grey area. Glasgow Airport is technically in Renfrewshire, but it's so close to Paisley that people often call it Paisley Airport. For our purposes, I'll treat it as Paisley.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** Valentine's Day is on February 14th, so Lorna's baby will be due around then. You could slot the rest of the week around it: maybe a couple of weeks before and after, with a few days off in between.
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
