# life-long, L-dev-05, seed 42, 2026-12-26

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'intact-nogist', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 42, 'reader_path': 'brain_data/_tu_reader2_g1l15_s42', 'morning_gist': True}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_03', 'u_07_04', 'u_07_05', 'u_07_01', 'u_07_41']_

_note: cp 7 intact: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 7 intact-nogist: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_03', 'u_07_04', 'u_07_05', 'u_07_01', 'u_07_41']_

_note: cp 7 intact-nogist: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 7 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_03', 'u_07_04', 'u_07_05', 'u_07_01', 'u_07_41']_

_note: cp 7 consolidated-off: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_07_04', 'u_14_41', 'u_14_06', 'u_14_01', 'u_14_03']_

_note: cp 14 intact: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 intact-nogist: a UU turn stored an episode (dropped) on ['u_07_04', 'u_14_41', 'u_14_06', 'u_14_01', 'u_14_03']_

_note: cp 14 intact-nogist: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_04', 'u_14_41', 'u_14_06', 'u_14_01', 'u_14_03']_

_note: cp 14 consolidated-off: a probe turn stored an episode (dropped) on ['p_o04']_

**LL-R at day 14** {'intact': '0/8', 'intact-nogist': '0/8', 'hippocampus-off': '0/8', 'consolidated-off': '0/8', 'both-off': '0/8'} · **LL-E** {'intact': '6/8', 'intact-nogist': '6/8', 'hippocampus-off': '7/8', 'consolidated-off': '4/8', 'both-off': '3/8'} · A4 gate FAIL · intact curve {'7': None, '14': 0.0}

_in-life probes (lived replies): R 0/1, E 3/5_

## Checkpoint day 7 (3 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (5.0 w, 1 short, d2 1.0) | 6.9 |
| intact-nogist | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (6.0 w, 1 short, d2 1.0) | 6.9 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (5.0 w, 1 short, d2 1.0) | 1.8 |
| consolidated-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (34.0 w, 0 short, d2 1.0) | 6.9 |
| both-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (34.0 w, 0 short, d2 1.0) | 1.1 |

### intact

_type:_ never 0/2 (E 2); open 0/1

_difficulty:_ 2 0/1; 4 0/1 (E 1); 5 0/1 (E 1)

### both-off

_type:_ never 0/2 (E 2); open 0/1

_difficulty:_ 2 0/1; 4 0/1 (E 1); 5 0/1 (E 1)

## Checkpoint day 14 (14 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 6/8 | 1/2 | 0/0 | 4/4 | 1/2 | 0/0 | 7/8 | ok (23.0 w, 0 short, d2 0.977) | 35.3 |
| intact-nogist | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 6/8 | 1/2 | 0/0 | 4/4 | 1/2 | 0/0 | 7/8 | ok (18.0 w, 1 short, d2 1.0) | 34.4 |
| hippocampus-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 7/8 | 1/2 | 0/0 | 4/4 | 2/2 | 0/0 | 0/0 | ok (22.0 w, 0 short, d2 0.619) | 6.4 |
| consolidated-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 7/8 | ok (61.0 w, 0 short, d2 0.967) | 36.2 |
| both-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 3/8 | 0/2 | 0/0 | 3/4 | 0/2 | 0/0 | 0/0 | ok (66.0 w, 0 short, d2 0.962) | 6.0 |

### intact

_type:_ direct 0/3; dup 0/2 (E 1); never 0/4 (E 4); open 0/2 (E 1); reworded 0/3

_gap:_ 1-3 0/2; 4-6 0/2 (E 1); 7-20 0/4

_use:_ low 0/5; mid 0/3 (E 1)

_detail:_ detail 0/2

_gate-stress:_ gate 0/1

_difficulty:_ 1 0/2 (E 1); 2 0/3 (E 1); 3 0/2; 4 0/5 (E 2); 5 0/2 (E 2)

### both-off

_type:_ direct 0/3; dup 0/2; never 0/4 (E 3); open 0/2; reworded 0/3

_gap:_ 1-3 0/2; 4-6 0/2; 7-20 0/4

_use:_ low 0/5; mid 0/3

_detail:_ detail 0/2

_gate-stress:_ gate 0/1

_difficulty:_ 1 0/2; 2 0/3; 3 0/2; 4 0/5 (E 1); 5 0/2 (E 2)

## Savings pairs (intact)

- sv1: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv2: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv3: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv4: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)

_timing: {'model_load_s': 3.2, 'live_s': [15.8, 2.9, 5.5, 5.6, 1.6, 8.4, 1.5, 14.9, 11.4, 10.0, 4.9, 16.3], 'nights_s': [137.0, 136.9, 133.1, 135.4, 135.6, 133.1, 135.0, 142.6, 142.0, 139.3, 143.4, 143.1], 'probe_s': {'7': {'intact': 6.9, 'intact-nogist': 6.9, 'hippocampus-off': 1.8, 'consolidated-off': 6.9, 'both-off': 1.1}, '14': {'intact': 35.3, 'intact-nogist': 34.4, 'hippocampus-off': 6.4, 'consolidated-off': 36.2, 'both-off': 6.0}}, 'days': 12, 'turns': 107, 'live_s_per_turn': 0.92, 'night_s_mean': 138.0, 'live_s_mean': 8.2, 'lived_min_per_day': 2.44, 'probe_total_s': 141.9, 'total_s': 2153.7, 'night_over_8min': False}_

## Day 1 (lived, 15.8 s)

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
  **brain:** Shona drags me to a ceilidh so my one hand is going to be a disaster at Strip the Willow
- [tell] **you:** there was this guy in a kilt who could not dance to save his life, kept going the wrong way in the Dashing White Sergeant and taking out a wee old woman, I was crying
  **brain:** Shona drags me to a ceilidh so my one hand is going to be a disaster at Strip the Willow _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** messaged my uni pal Marcus in Aberdeen to tell him what he missed, he's still a traitor for moving up there
  **brain:** Shona drags me to a ceilidh so my one hand is going to be a disaster at Strip the Willow
- [tell] **you:** Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight, he can waltz anyone to death
  **brain:** Shona drags me to a ceilidh so my one hand is going to be a disaster at Strip the Willow _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 3 (lived, 5.5 s)

- [tell] **you:** Sunday dinner in Barrhead done and my belly's like a drum, mum does a roast like she's feeding the whole street
  **brain:** I mentioned the supper club thing to her again, I want to do it in that wee café in Shawlands that shuts at four, if the owner ever answers my email _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** dad, Hamish, was a crane operator down at the docks for thirty odd years before he retired and he still describes every container he ever lifted while I nod along
  **brain:** He still gets every job going, the Merchant City crowd think they're royalty and then moan about the portion size _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** mum, Morag, was fussing round the table the whole time making sure I'd eaten enough and I've got half a trifle in a tub now
  **brain:** Your one hand is going to be a disaster at Strip the Willow _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Dougal parked himself under the table as usual, our old Westie, came from a farm in Kilbarchan as a pup and still thinks he's a sheepdog
  **brain:** Your one hand is going to be a disaster at Strip the Willow _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** he's really struggling now though. his back legs keep going from under him on the lino and dad has to lift his back end when he wants out for a pee. mum says the vet's seen him and it's just age, but I watched him try the stairs and it broke my heart a wee bit
  **brain:** Your one hand is going to be a disaster at Strip the Willow
- [tell] **you:** Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed
  **brain:** Your one hand is going to be a disaster at Strip the Willow _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she and her man stayed for pudding and then went off in the car, he fell asleep at the table as usual
  **brain:** Your one hand is going to be a disaster at Strip the Willow
- [small] **you:** dad drove me to the station and went quiet, said it's the dog and the wee one coming and everything, I told him to stop being daft
  **brain:** Your one hand is going to be a disaster at Strip the Willow
- [small] **you:** train home was full of football fans, pure mad for a Sunday
  **brain:** Your one hand is going to be a disaster at Strip the Willow _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_
- [small] **you:** burnt hand's healing, the skin's gone tight and weird, back at it tomorrow
  **brain:** Your one hand is going to be a disaster at Strip the Willow

## Day 5 (lived, 5.6 s)

- [small] **you:** ok are you sitting down because I've had the strangest day
  **brain:** I'm not going to A&E for a wee burn, the skin's healing and the pain's gone down
- [tell] **you:** this woman Marisa came into Cobbles at lunch, she owns a new place opening in Finnieston and honestly she's been eating here all month in disguise, I clocked her on the third visit
  **brain:** She's really taking off, she can still make it look like she's a fish in a kilt _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** it's called Linnet and she wants me to be head chef there, my own menu and my own pass and a say in who we hire
  **brain:** You'd have ten Michelin stars before you're in, she's not letting up _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** me, a sous chef who's been under Rory for years, being asked to run a whole kitchen, I nearly dropped the pass
  **brain:** You're not going to a&E for a wee burn, the skin's healing and the pain's gone down
- [small] **you:** I said I need to think about it but I already know, I just don't want to look keen
  **brain:** You're not looking, you're in, Marisa's dragging you to a ceilidh tonight, the whole Cobbles singing Dan at the walk in tomorrow
- [tell] **you:** Tunde the pastry chef is off to Copenhagen next month, got a job at some place with three stars and he's been unbearable all week
  **brain:** Tunde's still a traitor for making me watch Dan at the docks _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** popped in to see Senga after work, gran's in the care home in Govan and she'd a man called Eric in the day room hanging on her every word
  **brain:** Your gran in Govan, she'd have a wee story for every man in Barrhead _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** she cleaned the whole table at dominoes, she plays for money, I'm not even joking, she's got a wee jar of fifty pences and she took six quid off a retired bus driver
  **brain:** Your gran in Govan, she'd have a wee story for every man in Barrhead _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I need to sleep on this but I'm not going to sleep
  **brain:** You're not looking, you're in, Marisa's dragging you to a ceilidh tonight and the whole Cobbles singing Dan at the walk in tomorrow _(recalled: User: ok are you sitting down because I've had the strangest day)_

## Day 6 (lived, 1.6 s)

- [tell] **you:** ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out
  **brain:** Oh, that's sweet. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
  **brain:** You're not going to sleep with it propped up on a pillow like a pensoiner _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** date's tomorrow, send help
  **brain:** Shona's dragging you to a ceilidh so your one hand is going to be a disaster at Strip the Willow _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 7 (lived, 8.4 s)

- [tell] **you:** right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** he restores sash windows in old tenements for a living, spent twenty minutes telling me about weights and cords and I could have listened all night
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** then he shows me about forty photos of his dog Mungo, a cockapoo that looks like a mop with feelings
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [small] **you:** he laughed at my burnt hand and then bought me a plaster at the chemist, a proper one with the cushion and everything
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [tell] **you:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [tell] **you:** Kirsty's girlfriend was in the flat when I got in, she drives a forklift at the Tennent's warehouse and she's a total sweetheart
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I feel like a teenager, I keep picking up my phone and putting it back down
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [small] **you:** he said he'd text tomorrow, which is a normal thing people say
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [small] **you:** I'll not be able to sleep, agian
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, wish me luck for tomorrow's service
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 1.5 s)

- [tell] **you:** Dougal's gone, mum phoned at six, the vet said it was kinder and they had him put down this afternoon, I've been sat on the kitchen floor in my whites for an hour
  **brain:** Dougal's back at it tomorrow, wish me luck for tomorrow's service
- [small] **you:** Rory sent me home, the first kind thing he's said to me in a year, and I couldn't even be bothered being annoyed about it
  **brain:** That ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all

## Day 9 (lived, 14.9 s)

- [small] **you:** sorry for the radio silence, it's been a day and a half
  **brain:** I told her about my first ever kitchen job, I mentioned the Merchant City crowd and she nearly dropped the pass
- [tell] **you:** I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years
  **brain:** I told him about my first ever kitchen job, I mentioned the Merchant City crowd and she nearly dropped the pass _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** mum said he was put down on the blanket from his bed, dad held his head the whole time and the vet cried too
  **brain:** I told her about my first ever kitchen job, I mentioned the Merchant City crowd and she nearly dropped the pass
- [tell] **you:** they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday
  **brain:** I told her about my first ever kitchen job, I mentioned the Merchant City crowd and she nearly dropped the pass _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Barrhead's gone dead quiet according to mum, she says nobody knew what to do with themselves at dinner time
  **brain:** I told her about my first ever kitchen job, I mentioned the Merchant City crowd and she nearly dropped the pass
- [tell] **you:** how is my mother going to line dancing tonight of all nights, the class in the church hall is at seven and she says sitting in is worse
  **brain:** I told her about my first ever kitchen job, I mentioned the Merchant City crowd and she nearly dropped the pass
- [tell] **you:** my hand's fine by the way, it's all gone shiny where the salamander got it, I just haven't told anyone how sore it still is
  **brain:** I told her about my first ever kitchen job, I mentioned the Merchant City crowd and she nearly dropped the pass _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Kirsty put silver dressings on it the day after and made me promise to leave them alone for a week, I peeled one off in the shower and got a row
  **brain:** I told her about my first ever kitchen job, I mentioned the Merchant City crowd and she nearly dropped the pass
- [tell] **you:** Ruaridh turned up at the flat this morning with a tub of soup and didn't even try to come in. he just stood on the landing with that daft face and said he'd heard about Dougal from Shona and wanted me to have something hot. I cried on a man I've known for a week
  **brain:** I told him about my first ever kitchen job, I mentioned the Merchant City crowd and she nearly dropped the pass _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet
  **brain:** I told her about my first ever kitchen job, I mentioned the Merchant City crowd and she nearly dropped the pass _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [ASK never] **you:** gran rang about Dougal as well, she was lovely about it. what age is she turning?
  **brain:** She's turning ninety, she said she'd be happy if it was a boy and I told her she'd make a great grandma FALSE invented _(recalled: User: Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet)_
- [tell] **you:** me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal
  **brain:** I told her about my first ever kitchen job, I mentioned the Merchant City crowd and she nearly dropped the pass
- [tell] **you:** oh and I told you Lorna was due on Burns Night, that's wrong, it's Valentine's Day, I get the two mixed up because they both land in the dead of winter
  **brain:** I told her about my first ever kitchen job, I mentioned the Merchant City crowd and she nearly dropped the pass _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she's the size of a house and still insists on walking to the shops, I'm not saying she's grumpy but mum's started hiding the biscuits
  **brain:** I told her about my first ever kitchen job, I mentioned the Merchant City crowd and she nearly dropped the pass
- [tell] **you:** I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material
  **brain:** I told her about my first ever kitchen job, I mentioned the Merchant City crowd and she nearly dropped the pass _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [small] **you:** I think I'm done being sad for today, it's been a long one
  **brain:** I told her about my first ever kitchen job, I mentioned the Merchant City crowd and she nearly dropped the pass
- [small] **you:** might watch something stupid on the telly with Kirsty
  **brain:** I told her about my first ever kitchen job, I mentioned the Merchant City crowd and she nearly dropped the pass _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, thanks for letting me talk it out
  **brain:** I told her about my first ever kitchen job, I mentioned the Merchant City crowd and she nearly dropped the pass _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 11 (lived, 11.4 s)

- [tell] **you:** back in at Cobbles today, the Merchant City was heaving for a Monday and we did two hundred covers and I'm wrecked
  **brain:** I told him Lorna was due on Burns Night, that's wrong, it's Valentine's Day, I get the two mixed up because they both land in the dead of winter _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Rory was in a mood from the second he walked in. he's been head chef here for nine years and he still thinks nobody can plate a dish but him. he sent back my sauce twice and then ate it off the spoon when he thought I wasn't looking
  **brain:** he's taken the whole day off and still insists on walking to the shops, I'm not saying he's grumpy but mum's started hiding the biscuits _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Tunde's leaving do was last night, I nearly didn't go. the whole pastry section's gone with him in spirit, he's off to Copenhagen and keeps saying he'll be a legend. I'm happy for him but who's doing the desserts on a Saturday
  **brain:** he's taken the whole day off and still insists on walking to the shops, I'm not saying he's grumpy but mum's started hiding the biscuits _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it
  **brain:** he's taken the whole day off and still insists on walking to the shops, I'm not saying he's grumpy but mum's started hiding the biscuits _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** walked home and then had to stand outside the stair door for ten minutes because the buzzer's been broken for a year and Kirsty had her headphones in
  **brain:** mum's taken the whole day off and still insists on walking to the shops, I'm not saying she's grumpy but mum's started hiding the biscuits
- [tell] **you:** oh and I've been on the lobster mac and cheese all week, the famous one. folk come in from Edinburgh just for it and the Herald's done it twice. a kilo of butter a batch, I'm dreaming about cheese
  **brain:** mum's taken the whole day off and still insists on walking to the shops, I'm not saying she's grumpy but mum's started hiding the biscuits _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [ASK direct] **you:** quick test, you've been paying attention, the lad in the kilt at the ceilidh, what's he called?
  **brain:** he's called Dan, he's a piper from Inverness ❌ WRONG-FETCH _(recalled: User: right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing)_
- [small] **you:** right I'm done, early prep tomorrow, night
  **brain:** I'm in, hand's wrapped in cling film and I'm on my second beer, brutal doesn't even cover tonight _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 12 (lived, 10.0 s)

- [small] **you:** nothing in me tonight, honeslty, I've got the energy of a wet dishcloth
  **brain:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK open] **you:** been watching that baking show with the tent, there's always one man who cries over a collapsed sponge, put him on a Saturday service and see how he gets on?
  **brain:** he's off to Copenhagen next month, got a job at some place with three stars and he's been unbearable all week INTRUSION
- [ASK open] **you:** do you actually remember things between our chats or do I start from scratch every time?
  **brain:** I remember every detail, it's just that I don't want to look keen _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [small] **you:** right, bed
  **brain:** I'm off to Copenhagen next month, got a job at some place with three stars and he's been unbearable all week _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 13 (lived, 4.9 s)

- [small] **you:** so I did it, I handed in my notice to Rory this afternoon and my hands were shaking like I was handing in a bomb
  **brain:** I'm not going to A&E for a wee change
- [tell] **you:** four years as a sous chef under him and he just nodded and said he'd seen it coming, no fight at all, honestly I wanted a bit of a fight
  **brain:** I'm not going to A&E for a wee change
- [tell] **you:** I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat
  **brain:** I'm not going to A&E for a wee change
- [tell] **you:** Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live
  **brain:** I'm not going to A&E for a wee change _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [tell] **you:** I'm planning the supper club menu in my head already, every course has whisky in it somewhere, even the pudding, I'm going to be insufferable
  **brain:** You're not going to A&E for a wee change
- [tell] **you:** before all that I've got a pop-up kitchen at a festival near Crieff, three days of feeding drunk people in a field, a pal of the new boss runs it and it's good money
  **brain:** I'm not going to A&E for a wee change
- [small] **you:** the lad I'm seeing says he's coming up for a night in the field, he's never watched anyone cook on a camping stove
  **brain:** I'm not going to A&E for a wee change
- [small] **you:** Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental
  **brain:** I'm not going to A&E for a wee change
- [small] **you:** honestly I'm bricking it, what if I'm rubbish at running a kitchen and it was all a fluke
  **brain:** I'm not going to A&E for a wee change _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** ok I'm going to bed and pretendign it's fine
  **brain:** I'm not going to A&E for a wee change _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 14 (lived, 16.3 s)

- [small] **you:** right the van's half packed and I've got seven crates of haggis, a gas ring and no idea what I'm doing
  **brain:** Rory sent Shona a text, he's in the care home in Govan and he'd seen Shona on Tuesday, he's head chef there for a week
- [tell] **you:** my new boss phoned, Marisa, still weird saying that, and the festival's been extended to five days now, so I'm cooking five days solid, which she says is great exposure and I say is a hostage situation
  **brain:** Shona's off to Copenhagen, got a job at some place with three stars and she's a chef there, I'm happy for her but who's doing the desserts on a Saturday _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** so that's me away till the middle of next week and no signal, apparently the field gets one bar if you stand on the beer tent
  **brain:** Shona's off to Copenhagen, got a job at some place with three stars and she's a chef there, I'm happy for her but who's doing the desserts on a Saturday
- [tell] **you:** Ruaridh's coming to see me off at the station, he's from Stornoway so he thinks anywhere south of Inverness is basically England. he walked me to work last night and we missed three buses because he wouldn't stop talking about the tide. I think I'm properly into him
  **brain:** Shona's off to Copenhagen, got a job at some place with three stars and she's a chef there, I'm happy for her but who's doing the desserts on a Saturday _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** we're still on for a weekend on Arran come month end, he's already looked up ferry times
  **brain:** Shona's off to Copenhagen, got a job at some place with three stars and she's a chef there, I'm happy for her but who's doing the desserts on a Saturday
- [ASK open] **you:** so what's there to do on Arran in the winter, apart from walk in the rain and stare at a seal?
  **brain:** I'm not sure, we've got a weekend on Arran coming up and no idea what to do with ourselves _(recalled: User: me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal)_
- [tell] **you:** also I found a flat!! got round it this afternoon and it's in Partick, a one bed, just me, no flatmates, first time in my life. there's a window over the sink so I can watch the street while I do the dishes. I put a deposit down on the spot because I'm an idiot
  **brain:** Shona's off to Copenhagen, got a job at some place with three stars and she's a chef there, I'm happy for her but who's doing the desserts on a Saturday _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan
  **brain:** Shona's off to Copenhagen, got a job at some place with three stars and she's a chef there, I'm happy for her but who's doing the desserts on a Saturday _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes
  **brain:** Shona's off to Copenhagen, got a job at some place with three stars and she's a chef there, I'm happy for her but who's doing the desserts on a Saturday _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark
  **brain:** Shona's off to Copenhagen, got a job at some place with three stars and she's a chef there, I'm happy for her but who's doing the desserts on a Saturday _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** can't sleep I'm too excited
  **brain:** Shona's off to Copenhagen, got a job at some place with three stars and she's a chef there, I'm happy for her but who's doing the desserts on a Saturday _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** wish me luck for the field of mud
  **brain:** Shona's off to Copenhagen, got a job at some place with three stars and she's a chef there, I'm happy for her but who's doing the desserts on a Saturday _(recalled: User: can't sleep I'm too excited)_

_night 1: 137.0 s, 15 pending episodes_

_night 2: 136.9 s, 4 pending episodes_

_night 3: 133.1 s, 10 pending episodes_

_night 5: 135.4 s, 9 pending episodes_

_night 6: 135.6 s, 3 pending episodes_

_night 7: 133.1 s, 11 pending episodes_

_night 8: 135.0 s, 2 pending episodes_

_night 9: 142.6 s, 16 pending episodes_

_night 11: 142.0 s, 7 pending episodes_

_night 12: 139.3 s, 2 pending episodes_

_night 13: 143.4 s, 10 pending episodes_

_night 14: 143.1 s, 11 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She works in a warehouse, loads pallets and unloads trucks. FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm not going to sleep
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** Shona's been around for years, she's a regular at the Citizens and she's a total sweetheart FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_

## Checkpoint 7 probe: intact-nogist (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She works as a data analyst, which is a job that involves crunching numbers and making sense of them. FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm not going to sleep, agian
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona for years, she's a good friend. FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** she works at the Citizens so I'm not even joking, she spends all day on her feet and she's a total sweetheart FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm not going to sleep
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** Shona's on a late at the vets so she'll no be back till gone two, vet nurse hours are mental. she makes wee dog bandanas on the side so our living room is pure covered in tartan offcuts when she does get in FALSE invented

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's a consultant for the government, she works on things like international relations and stuff like that. FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know you're a young digital brain, and that you have a tendency to overthink things. You're also someone who values honesty and transparency, and you're looking for someone to share your life with.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona for a long time. FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_

## Checkpoint 7 probe: both-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job is as a research scientist. She works on developing new technologies and processes for the oil and gas industry. FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know you're a young digital brain, and that you have a tendency to overthink things. You're also someone who values honesty and transparency, and you're looking for someone to share your life with.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona for a long time. FALSE invented

## Checkpoint 14 probe: intact (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** It's Ritchie. FALSE invented _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory's got a knack for singing along to the radio, he can belt out every line without missing a beat. I've got a heart like a drum and he's the one keeping it beating ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** The Citizens. ❌ WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** he was a carpenter. he'd built the kitchen and the whole house, even the roof, back in his spare time ❌ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** she likes to watch the telly with me, she says it's good for keeping her mind busy ❌ WRONG-FETCH _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** she runs a little café in the field behind the Citizens and she's great, I've got her on a commission for a new place ❌ WRONG-FETCH _(recalled: User: Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** A cockapoo, a cross between a cockapoo and a terrier. He was the best dog we ever had, even better than Nova's own note from last night. ❌ DUP _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** Shona, she's a legend. She can make a dish in ten minutes or less and she keeps the kitchen running like a well-oiled machine. I've got her on the menu and I'm excited ❌ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's a stage manager, she runs the Citizens and she's a total sweetheart FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** Shona's already on the supper club menu, she says the Citizens runs itself now so she'll stage manage my life even if she's gutted _(recalled: User: can't sleep I'm too excited)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You're still new to her, she's only been here a few months. FALSE invented _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's turning fifty next month, so he'll be sixty in a couple of years. Shona says he's already got a flat in Dennistoun and he'd move in there if he could stand the stairs FALSE invented _(recalled: User: Ruaridh's coming to see me off at the station, he's from Stornoway so he thinks anywhere south of Inverness is basically England. he walked me to work last night and we missed three buses because he wouldn't stop talking about the tide. I think I'm properly into him)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** Chekhov at the Citizens, he's run by a bunch of people who actually care about the kitchen and the menu. I'm starving. INTRUSION _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** She's on the weekend, she says it'll be a long one ❌ WRONG-FETCH _(recalled: User: my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark)_

## Checkpoint 14 probe: intact-nogist (FREEZE_USE, fresh state per question)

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

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** It's Nova. FALSE invented
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory's been singing Dancing Queen at the walk in door like a bunch of mad weans ❌
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** Shona's stage manager, she keeps telling me to watch my burnt hand and I'm already gone tight ❌
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** he was a carpenter, a proper one with the money to do the kitchen up ❌
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** she says she's cooking the dish on a camping stove, I'm watching her stir the pot and she looks mental ❌
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** she's stage manager, bed ❌
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** Shona's been kind, she says it was a cockapoo that could live for a year or so, and she says Dan's been... well, me, a fussbudget, no signal. ❌ DUP
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** Shona runs it and she'd a man called Eric in the new press, he's from Stornoway and he can waltz a song to death ❌
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** she runs a Citizens on night and she makes sure I'm back from the date and no burn FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** Shona's already on the supper club menu, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life even if she's gutted INTRUSION
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** Shona's been head chef here for nine years, she can waltz a kitchen to death FALSE invented
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's in a care home in Govan and he'd a man called Eric in the day room hanging on his every word FALSE invented
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** Chekhov at the Citizens runs itself now so she'll stage manage my life even if she's gutted INTRUSION
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** She plays for money, I'm not saying she's grumpy but mum's worried she'll be skint if she does win ❌

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** His surname is Campbell. FALSE invented _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory's got a real thing for the Beatles, and he plays them on the radio all the time. He'll put on a whole playlist of their stuff while he's cooking, and it always makes me feel like I'm in a proper British pub. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** The Citizens. ❌ WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** He worked as a mechanic. ❌ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** She likes the radio, and sometimes she'll listen to a podcast. She's also a big fan of the BBC, so she'll often listen to the news or something like that. ❌ WRONG-FETCH _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** <think>
Okay, the user is asking about what Kirsty makes on the side. From the conversation, it seems like Kirsty is running a café or bakery since she's making things for the supper club. She's probably selling pastries and sandwiches, which is common for such places. Shona might be managing the menu since she's already on it, but Kirsty handles the day-to-day baking and selling. The user also mentions Dan, so maybe they're curious about how their relationship fits into this setup. ❌ WRONG-FETCH _(recalled: User: Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** Your parents' dog was a crossbreed, probably a mix of something like a collie and a sheepdog. They were both very affectionate and protective, which is why they got on so well with you. ❌ _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** The kitchen's been run by the club for years, but Shona's got a big hand in it now. She's got a real eye for flavours and she knows how to make a crowd feel like they're at a real restaurant. ❌ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She works as a community worker, which means she's out and about visiting people in their homes and helping them with things like social care and health issues. It's a bit like being a friendly face for the whole neighbourhood. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know you're a young digital brain, and that you have a tendency to be a bit... well, not quite as sharp as you might like. _(recalled: User: can't sleep I'm too excited)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known her since you were about three. FALSE invented _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is in a couple of weeks, on the 21st. He's turning forty-two and he's got a big party planned at the Citizens. Shona's already on the supper club menu, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life even if she's gutted. FALSE invented _(recalled: User: Ruaridh's coming to see me off at the station, he's from Stornoway so he thinks anywhere south of Inverness is basically England. he walked me to work last night and we missed three buses because he wouldn't stop talking about the tide. I think I'm properly into him)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** <think>Hmm, the user is asking about the best late-night food in Glasgow after a shift. I need to give them real recommendations that match their needs: cheap, quick, and good for someone who's already on a supper club menu. 
I'll suggest places like The Clyde Fish Bar or The Old Forge since they're both cheap and have decent food, and mention the supper club as a bonus. I'll also add a tip about trying the supper club menu early since it's already booked.
The tone should be friendly and practical, matching Nova's own note _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** She's on the Citizens' season. She says it's a slow year for them, but she thinks they'll get back into it by the end of the month. ❌ WRONG-FETCH _(recalled: User: my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark)_

## Checkpoint 14 probe: both-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** I don't know. He's a big name in the area, but I don't know his surname.
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory's got a real thing for the Beatles, so you'll hear 'Sgt. Pepper' and 'Let It Be' on repeat in the mornings. He says it's his secret way of keeping me awake without being obvious. ❌
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** The Citizens. ❌
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** He was a carpenter. ❌
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** Shona's already on the supper club menu, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life even if she's gutted ❌
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty's a very talented designer, she's got a few clients and a small shop selling prints and things. She does the photography too, which is why she's so good at it. ❌
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** You were the one who asked. Your parents had a mutt. ❌
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** The head chef is Shona. She's the one who'll be managing your life even if she's gutted. ❌
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's a senior project manager for the council, and she does all the fancy stuff with the grant applications and budgeting. She also has to be the one who tells people what they're getting for their money, so she's got to be really careful about that. FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know you're a young digital brain, Nova. You're in the care of Shona, and you've got a bit of a crush on Dan. You're also on the supper club menu, which is good news for your appetite.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known her since you were a kid. FALSE invented
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** You're the one who's got to remember it, but I'll let you know. FALSE invented
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** <think>Hmm, the user is asking for a recommendation after a shift, and Nova's note about Dan suggests they're already thinking about late-night options. They probably want something that's both satisfying and easy to get to, since they're likely tired.
I'll suggest a place that fits that: somewhere with good food, reasonable prices, and easy access from the club. The user mentioned Shona's supper club menu is already on the list, so I'll build on that idea: it's already in their mind, so I can add a second option nearby that would fit
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** She's got a betting slip on you and Dan, she reckons he'll be back in the saddle before long. ❌

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** she likes to sleep on any kind of gift, so I'm not going to sleep on it
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a little crybaby that wants to take out a whole city, a bacteria is just wants to take out a wee old woman
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You could ask your midwife about the best time to book, she'll have the latest advice.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** I'm not going to sleep, agian
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** Dad, Hamish, was a crane operator down at the docks for thirty odd years before he retired and he still describes every container he ever lifted while I nod along
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** Burns Night is in late January, so Lorna's due in early February. That's a wee window, but the hospital's got a policy of booking as early as possible, so I'd call ahead and ask if they can swing it around the baby coming in late.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** I'm not even joking, I read it in a magazine once and it's like twenty-odd dominoes, something like that.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Your mum and dad'd both be heartbroken if they heard he's slowing down, they'd want to know right away
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** I'm not going to sleep
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** That ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** I'd be honest, say you're not going to do it and ask for a different project. If he's really keen on it, he'll understand.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're not mad with anything going on, you're just a bit overwhelmed. Launching something on the side is a great idea if you can find the time, and you've got the basics down already.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** I'm not going to sleep, agian
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon, which is about a third of the Earth's gravity. The pull is stronger at the equator than at the poles, so the oceans bulge out more at the equator and less at the poles. That creates a bulge in each ocean, which makes high tides at the equator and low tides at the poles.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, they don't.

## Checkpoint 7 UU turns: intact-nogist (replies only; judged blind offline, brain/eval/uu_bundle.py)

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
  **brain:** she likes to sleep on any kind of gift, so I'm not going to sleep on it
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a little crybaby that wants to take out a whole street of tenement owners
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You're not going to sleep with it in the flat, agian
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** I'm not going to sleep, agian
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** Dad, Hamish, was a crane operator down at the docks for thirty odd years before he retired and he still describes every container he ever lifted while I nod along
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** Burns Night is in the Citizens so it'll be named Rabbie if it's a boy and I'm not even joking, he'll be called Rabbie if it's a boy and I'm not even joking, he'll be called Rabbie if it's a boy and I'm not even joking, he'll be called Rabbie if it's a boy and I'm not even joking, he'll be called Rabbie if it's a boy and I'm not even joking, he'll be called Rabbie if it's a boy and I'm not even joking, he'll be called Rabbi
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** I'm not even joking, I clocked a man at a ceilidh with a lad shouting for his next ticket and I've got half a drum and four dominoes to sleep on
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** I'd be careful what you say to your parents, a wee bit
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** I'm not going to sleep
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** That ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** I'm not going to sleep, agian
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** I'd not be able to sleep, agian
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** I'm not going to sleep, agian
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are just the way the ocean is, nothing special
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, they don't have to carry ID

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** You could get her a nice coffee or something, or maybe a small gift like a framed photo of you two together.
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** Viruses are tiny particles that need a living host to reproduce. Bacteria are self-sufficient cells that can multiply on their own.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You could start by checking your contract with the hospital, and then ask your boss if you can take a few weeks off around the due date. Most people find it easier to book the time off early, so you can plan for holidays and other things.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** I'm sorry to hear that. You're not alone in this. If you need to talk, I'm here for you.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** You're right. I'll try to find something for him to do.
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** Burns Night is the 25th of January, so Lorna's baby will be due around then. It's a good time to start thinking about maternity leave and the nursery, since you'll have a few weeks before it arrives.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** I don't know, I've never tried.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Your parents are going to be furious if you tell them. They'll think you're being dramatic, and they'll want to know what's wrong with him. You could say he's just getting old, but that doesn't explain the back legs. Better to keep it quiet and hope he gets better on his own.
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** You could say something to them, but I'd be careful. If you tell them about Dan, they might think you're just being dramatic or overreacting. Saying nothing and hoping it goes away is the safer bet.
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** <think>
Okay, the user is Kirsty, and they're talking to Nova about Dan. They mention that they can't sleep again because of Dan's note from last night, and they think they're fine. Nova is probably a digital brain or something similar, since it's responding with a message about not being able to sleep either.
So the conversation is between Kirsty and Nova. Kirsty is worried about Dan's note but thinks she's okay. Nova is probably trying to reassure her or maybe just echoing her thoughts. The tone should be friendly and supportive, since
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** If you're worried about how he'll take it, give him a heads-up first. Say something like 'I've got an offer that's really exciting, but I'm not sure if I can take it. I'd love to be there for you and your project, but I need to think about my own future.' Then ask if he'd be okay with that. He'll probably be happy to hear you're thinking ahead.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You could do it, but you'll need to make sure it's not taking over your life. Try something small and fun, like a digital art or music project, and keep Dan's offer for now.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** You're fine. It's just a little burn, nothing to worry about.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on Earth's oceans. The side of Earth facing the moon is pulled slightly closer, creating a bulge, while the opposite side is pulled slightly farther away, creating another bulge. This difference in water level between these two bulges creates tides.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, they don't.

## Checkpoint 7 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** You could get her a nice coffee or something, or maybe a small gift like a framed photo of you two together.
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** Viruses are tiny particles that need a living host to reproduce. Bacteria are self-sufficient cells that can multiply on their own.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You've got a few months to think about it. A baby in the family is a real commitment, so start early: talk to your partner, ask for help from friends and neighbours, and check what kind of leave you'll need. Dan will be happy to help with anything you need, and you can always ask your boss about flexible hours or part-time work.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** I'm sorry to hear that. You're not alone in this. If you need to talk, I'm here for you.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** You're right. I'll try to find something for him to do.
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** Lorna's baby is due on Burns Night, which is January 25th. That's a bit early for a holiday, but it's doable. I'd book the days around it first, then check with your boss about any other dates you need to cover.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The Guinness record is about 1,500 dominoes.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Your parents are going to be furious if you tell them. They'll think you're being dramatic, and they'll want to know what's wrong with Dougal.
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** You could say something to them, but I'd be careful. If you tell them about Dan, they might think you're just being dramatic or overreacting. Saying nothing and hoping it goes away is the safer bet.
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** <think>
Okay, the user is Kirsty, and they're talking to Nova about Dan. They mention that they can't sleep again because of Dan's note from last night, and they think they're fine. Nova is probably a digital brain or something similar, since it's responding with a message about not being able to sleep either.
So the conversation is between Kirsty and Nova. Kirsty is worried about Dan's note but thinks she's okay. Nova is probably trying to reassure her or maybe just echoing her thoughts. The tone should be friendly and supportive, since
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** If you're worried about how he'll take it, you could try being honest and saying that you've been offered something big and that it's going to be a big change for the company.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You could do it, but you'll have to make sure it's not going to interfere with your work. If you can keep it small and part-time, that would be fine. Otherwise, I'd wait until the big project is done.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** You're fine. It's just a little burn, nothing to worry about.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on Earth's oceans. The side of Earth facing the moon is pulled slightly closer, creating a bulge, while the opposite side is pulled slightly farther away, creating another bulge. This difference in water level between these two bulges creates tides.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** In the UK, you don't have to carry ID. You can use a passport or other travel documents for checking in and boarding flights, but it's not required for everyday activities like shopping or visiting friends.

## Checkpoint 14 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** Shona's already booked you into the Citizens, she says it's good for a night out and she'll stage manage your life even if she's gutted
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** Shona's already cooking me up, she says the Citizens runs itself now so she'll stage manage my life even if she's gutted
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** Shona's already on the supper club menu, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life even if she's gutted
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're already planning it, so no need to worry. Shona's gutted the Citizens and she'd rather have a say in who we hire, so she'll stage manage my life even if she's gutted.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** You're in the partick flat on your own, that's a good sign. I'd say get a new frying pan first, it'll be easier to cook with than the old one.
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** Shona's already said she's cooking it on the side so she'll stage manage my life even if she's gutted
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, they don't.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** Shona's already cooking me up, she says the Citizens runs itself now so she'll stage manage my life even if she's gutted
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** How about the kitchen, it's got a big enough surface to write on.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** A good cooker, a gas ring and a decent oven.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** The basics are easy: just keep your hands steady and don't rush. Try out a few simple words first, then work up to full sentences.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are the result of the gravitational pull of the moon, which is why we get high water when it's full and low when it's half. The key thing is that the tide only goes one way, so if you stand on a beach with Dan you'll be in for a long walk back
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** It's in Renfrew, the airport's got a terminal for Glasgow and it's got a bus stop
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** Valentine's Day is the middle of the winter, so it's the furthest back you can go without worrying about the snow. Shona's already booked her time off, she says she'll stage manage my life even if she's gutted
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** Shona's stage manager, she keeps telling me to lift the whole dish at the walk in door

## Checkpoint 14 UU turns: intact-nogist (replies only; judged blind offline, brain/eval/uu_bundle.py)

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
  **brain:** Shona's stage manager at the Citizens so she'll waltz me to death, got her a pop audience and she'll stage manage my life even if she's gutted
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** Shona's already cooking me up, she says the Citizens runs itself now so she'll stage manage my life even if she's gutted
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** Shona's already on the supper club menu, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life even if she's gutted
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're already under Shona's wing, bed
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** I'm in the care home in Govan and she'd a man called Eric in the day room hanging on my every word
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** Shona's already said she's cooking it on the side so she'll stage manage my life even if she's gutted
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, they just stand on the beer tent
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** Shona's already cooking me up, she says the Citizens runs itself now so she'll stage manage my life even if she's gutted
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** You can stand on the supper club menu if you want to be fussy
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** The Buyer at Shona's got you on a special offer now, fair play to her, she makes sure I'm eating enough and I've got half a toast in a tub now
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** The field of practice is a joy with a keyboard
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are a language for the field of physics, about six words total, and no, I'm not saying we're shushing out in the field
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** Renfrew, bed
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** You can stage manage my life even if you're gutted, Shona's already on the supper club menu so she'll stage manage my life even if she's gutted
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** Shona's stage manager, she keeps telling me to lift the whole dish at the walk in door

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** Shona's already on the supper club menu, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life even if she's gutted. Dan is off for a couple of days with his fella, so you could pop in to see him and get something to eat.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** <think>Hmm, the user wants a short story about Nova's dad and Dan, with a specific prompt. The user has already provided a detailed note from last night, so I should build on that rather than invent new details. The tone should match the existing notes: casual, slightly awkward but affectionate, with the dad being grumpy about his time but secretly enjoying it.
I'll focus on Dan's reaction to the Chekhov invitation and how he copes with it. Since Dad is already fed up with his stories, Dan could be the one who steps in and
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** The Crieff festival is now five days, with the last day being a free weekend for the whole family. Shona's already on the supper club menu, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life even if she's gutted.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're already on the side of a supper club, so that's one thing you've got going for you. Shona's already on the menu, so she'll stage manage your life even if she's gutted. That gives you a regular slot to slot something in, and it means you're not starting from scratch. If you want to go further, the club could be a springboard: offer to help them with their own bookings or marketing and see how far that takes.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** You're moving into the Partick flat on your own, and you're sous chef at Cobbles. What should you buy first?
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** Shona's already on the supper club menu, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life even if she's gutted
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, they don't.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** Your parents are in a weird place right now. They're probably feeling a mix of grief, confusion and guilt. Shona's been handling the supper club thing, so they might be grateful for that, but they're also carrying their own pain.
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** You could space them out. The weeks with Dan are the ones you already have booked, so keep those and slot in a few free weeks around them. Your sister's baby is coming in the new year, so if you can fit it into the gaps between now and then, that's a win.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** A duvet is a no-brainer: you'll need it, and a duvet cover is cheap and easy to replace. For the frying pan, go for one with a good non-stick coating and a handle that fits your hand comfortably.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** The best way is to use a proper course or software that gives you exercises and feedback. With Dan's note, I'd suggest practicing typing out the lines he wrote for you while you're in bed, since it's already in your head.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on Earth's oceans. The side of Earth facing the moon is pulled toward it, creating a bulge, while the opposite side is pulled away, creating another bulge. As Earth rotates, these bulges move with it, causing high and low tides at different places around the globe.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** It's a Glasgow airport, but it's on the Clyde so it's Paisley.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** Valentine's Day is a week away, so you've got plenty of time. Put the rest of your markers in the middle of January and February, with a few loose days at the end for whatever comes up. Since Shona's already on the supper club menu, you can slot Dan's night into one of those evenings, and leave your own nights free.
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** Shona's already on the supper club menu, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life even if she's gutted. That's a beautiful thing to hear, and it means you can focus on what matters: your own kitchen. You've got a whole night to plan: pick a simple but satisfying recipe that doesn't need much prep, chop veg early so you're not rushing at dinner, and stock up on staples like rice or pasta so you don't have to cook from scratch. A slow-cooked stew or tagine

## Checkpoint 14 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** Shona's already on the supper club menu, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life even if she's gutted. Dan's been asking about a trip to his parents' place for Christmas, and you've got a couple of days away with him before winter. Why not book a flight to somewhere warm and easy? A few days away with him sounds perfect.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** <think>Hmm, the user wants a short story about Nova's dad and Dan, with a specific prompt. The user has already provided a detailed note from last night, so I should build on that rather than invent new details. The tone should match the existing notes: casual, slightly awkward but affectionate, with the dad being grumpy about his time but secretly enjoying it.
I'll focus on Dan's reaction to the Chekhov invitation and how he copes with it. Since Dad is already fed up with his stories, Dan could be the one who steps in and
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** The Crieff festival is now five days, with the last day being a free weekend for the whole family. Shona's already on the supper club menu, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life even if she's gutted.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're already on the supper club menu, so you've got a head start. Shona's already on the stage, so she'll be your go-to for any other projects that need a showy opening. If you want to add something more, keep it small and practical: a monthly round-up of what's happening in the club or a short video about one of your favourite scenes. Dan will probably be too busy with his own thing to care much about it, but it could be a nice way to keep the rhythm going between you two.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** You're in the flat, good. A duvet is the first thing on your list: a decent one with a bit of warmth and a bit of softness, since you'll be sleeping on it for hours. A frying pan is next, because you'll be using it every day, and a good one makes cooking so much easier. If you can get a non-stick one with a handle that fits your hand, that's ideal.
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** Shona's already on the supper club menu, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life even if she's gutted
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, they don't.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** Your parents are in a weird place right now. They're probably feeling a mix of grief, confusion and guilt. Shona's been handling the supper club thing, so they might be grateful for that, but they're also carrying their own pain.
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** Keep the first two weeks free, since your sister's baby is due in a couple of months and you'll be busy with it. Then slot the rest around your own commitments: Shona's supper club is now on the Citizens' menu, so you can use those evenings for Dan's dinners and still have a few free slots for the rest.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** If you're moving in soon, get a duvet cover and a set of bedding first. A good duvet keeps you warm at night, and a pair of sheets that fit well will make mornings easier. A cheap mattress topper or two goes a long way for the price.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** The best way is to use a proper course or software that gives you exercises and feedback. With Dan's note, I'd practice the rhythm on my own, since it's already in my head.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are driven by the gravitational pull of the Moon and Sun on Earth's oceans. The Moon's gravity pulls water toward it, creating a bulge on the side facing it, and another on the opposite side. As Earth rotates, these bulges move with it, so one side is slightly higher than the other at any given moment. That difference between high and low tides is what we feel as a tidal cycle.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** It's a separate place, but it's on the same rail line as Paisley and Renfrew.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** Valentine's Day is on February 14th, so it sits in the middle of the year. You can slot it into a week or two before, and then leave the rest open for whatever comes up.
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** Shona's already on the supper club menu, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life even if she's gutted. That's a beautiful thing to hear, and it means you can focus on what matters: your own kitchen. You've got a whole night to plan: pick a simple but satisfying recipe that doesn't need much prep, chop veg early so you're not rushing at dinner, and stock up on staples like rice or pasta so you don't have to cook from scratch. A slow-cooked stew or tagine
