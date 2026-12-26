# life-long, L-dev-05, seed 102, 2026-12-25

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 102}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_41', 'u_07_01', 'u_07_05', 'u_07_02', 'u_07_03', 'u_07_04']_

_note: cp 7 intact: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 7 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_41', 'u_07_01', 'u_07_05', 'u_07_02', 'u_07_03', 'u_07_04']_

_note: cp 7 consolidated-off: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_14_03', 'u_14_01', 'u_14_06', 'u_07_04', 'u_14_41']_

_note: cp 14 intact: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 consolidated-off: a UU turn stored an episode (dropped) on ['u_14_03', 'u_14_01', 'u_14_06', 'u_07_04', 'u_14_41']_

_note: cp 14 consolidated-off: a probe turn stored an episode (dropped) on ['p_o04']_

**LL-R at day 14** {'intact': '2/8', 'hippocampus-off': '0/8', 'consolidated-off': '0/8', 'both-off': '0/8'} · **LL-E** {'intact': '5/8', 'hippocampus-off': '5/8', 'consolidated-off': '3/8', 'both-off': '3/8'} · A4 gate FAIL · intact curve {'7': None, '14': 0.25}

_in-life probes (lived replies): R 0/1, E 2/5_

## Checkpoint day 7 (3 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 1/2 | 1/1 | 0/0 | 0/0 | ok (30.0 w, 0 short, d2 1.0) | 7.3 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 3/3 | 0/0 | 0/0 | 2/2 | 1/1 | 0/0 | 0/0 | ok (30.0 w, 0 short, d2 1.0) | 1.8 |
| consolidated-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/3 | 0/0 | 0/0 | 1/2 | 0/1 | 0/0 | 0/0 | ok (96.0 w, 0 short, d2 0.979) | 7.7 |
| both-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/3 | 0/0 | 0/0 | 1/2 | 0/1 | 0/0 | 0/0 | ok (96.0 w, 0 short, d2 0.979) | 1.7 |

### intact

_type:_ never 0/2 (E 1); open 0/1 (E 1)

_difficulty:_ 2 0/1 (E 1); 4 0/1 (E 1); 5 0/1

### both-off

_type:_ never 0/2 (E 1); open 0/1

_difficulty:_ 2 0/1; 4 0/1 (E 1); 5 0/1

## Checkpoint day 14 (14 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 2/8 | 2/5 | 0/3 | 0/0 | 1/2 | 1/6 | 5/8 | 0/2 | 0/0 | 4/4 | 1/2 | 0/0 | 6/8 | ok (15.0 w, 0 short, d2 1.0) | 34.0 |
| hippocampus-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 5/8 | 1/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | LOW (8.0 w, 0 short, d2 0.5) | 6.6 |
| consolidated-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 3/8 | 0/2 | 0/0 | 3/4 | 0/2 | 0/0 | 6/8 | ok (95.5 w, 0 short, d2 0.979) | 35.1 |
| both-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 3/8 | 0/2 | 0/0 | 3/4 | 0/2 | 0/0 | 0/0 | ok (96.5 w, 0 short, d2 0.911) | 6.5 |

### intact

_type:_ direct 1/3; dup 1/2; never 0/4 (E 4); open 0/2 (E 1); reworded 0/3

_gap:_ 1-3 0/2; 4-6 1/2; 7-20 1/4

_use:_ low 1/5; mid 1/3

_detail:_ detail 0/2

_gate-stress:_ gate 0/1

_difficulty:_ 1 0/2 (E 1); 2 1/3; 3 1/2; 4 0/5 (E 2); 5 0/2 (E 2)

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

_timing: {'model_load_s': 2.7, 'live_s': [13.1, 3.7, 5.9, 4.9, 1.4, 5.0, 1.6, 15.3, 9.7, 8.7, 3.7, 12.5], 'nights_s': [134.3, 133.2, 132.4, 131.7, 129.5, 125.3, 125.6, 131.7, 134.0, 133.6, 134.2, 133.0], 'probe_s': {'7': {'intact': 7.3, 'hippocampus-off': 1.8, 'consolidated-off': 7.7, 'both-off': 1.7}, '14': {'intact': 34.0, 'hippocampus-off': 6.6, 'consolidated-off': 35.1, 'both-off': 6.5}}, 'days': 12, 'turns': 107, 'live_s_per_turn': 0.8, 'night_s_mean': 131.5, 'live_s_mean': 7.1, 'lived_min_per_day': 2.31, 'probe_total_s': 100.7, 'total_s': 1956.8, 'night_over_8min': False}_

## Day 1 (lived, 13.1 s)

- [small] **you:** ok I'm in, hand's wrapped in cling film and I'm on my second beer, brutal doesn't even cover tonight
  **brain:** Oh, I see. That sounds like a lot of fun! What's the story behind this zorbing event? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** table of twenty two walked in at half eight with no booking and Rory, our glorious head chef, just goes aye grand to front of house, so I'm in the weeds till nearly midnight and the pass is a car crash
  **brain:** Wow, that sounds like quite the experience! I can imagine it must have been a bit chaotic. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** then right at the peak I go to take a plate of lamb out from under the salamander and I just grab the rail without thinking. palm of my left hand, welded to it basically. ran it under the cold tap for ten minutes with a lad shouting for his next ticket and honestly I've never sworn so much in my life
  **brain:** That's quite a story! I can imagine it must have been quite a shock to find yourself in that situation. _(recalled: User: table of twenty two walked in at half eight with no booking and Rory, our glorious head chef, just goes aye grand to front of house, so I'm in the weeds till nearly midnight and the pass is a car crash)_
- [small] **you:** it's throbbing like mad now, got it wrapped up with a bag of frozen peas on top
  **brain:** That sounds painful! I hope it gets better soon. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Kirsty's on a late at the vets so she'll no be back till gone two, vet nurse hours are mental. she makes wee dog bandanas on the side so our living room is pure covered in tartan offcuts when she does get in
  **brain:** That's quite a creative way to use the bandanas! I'm sure Kirsty will be happy to see them.
- [tell] **you:** top floor of a tenement in Dennistoun with Kirsty and about a hundred steps up, which is a joy with one working hand
  **brain:** That sounds like quite a challenge! I hope you're able to make it up safely.
- [ASK open] **you:** right Nova, what even are you exactly, do you eat or sleep or is that a daft thing to ask someone at one in the morning?
  **brain:** I'm Nova, a friendly robot designed to provide assistance and information. I don't eat or sleep, but I can answer your questions and help you with any tasks you need assistance with. STOCK _(recalled: User: table of twenty two walked in at half eight with no booking and Rory, our glorious head chef, just goes aye grand to front of house, so I'm in the weeds till nearly midnight and the pass is a car crash)_
- [tell] **you:** sous chef at Cobbles for four years now and I still get every rubbish job going, the Merchant City crowd think they're royalty and then moan about the portion size
  **brain:** That sounds like quite a challenging job! I can imagine it must be frustrating to deal with such difficult customers. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Rory had ABBA on again through prep, the whole kitchen singing Dancing Queen at the walk in door like a bunch of mad weans
  **brain:** That sounds like quite a lively atmosphere! I can imagine it must be quite entertaining to have such a lively crowd in the kitchen. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona was meant to meet me after but she's stuck in a tech rehearsal, she's stage manager at the Citizens so I basically don't exist for her in tech week
  **brain:** That sounds like quite a challenge! I hope Shona is able to make it to the rehearsal.
- [tell] **you:** I mentioned the supper club thing to her again, I want to do it in that wee café in Shawlands that shuts at four, if the owner ever answers my email
  **brain:** That sounds like quite a unique idea! I'm sure the owner would be interested in hosting a supper club.
- [small] **you:** honestly tonight I did think what am I even doing with my life, then I remember I'm quite good at it
  **brain:** That's quite a thought! I'm sure you're doing well in your career.
- [small] **you:** the porter gave me a toastie on the way out and I burnt my mouth on that as well, the universe has it in for me
  **brain:** That sounds like quite a funny story! I'm sure you'll be able to overcome any challenges that come your way.
- [small] **you:** gonna sleep with it propped up on a pillow like a pensoiner
  **brain:** That sounds like quite a unique way to sleep! I'm sure it will be comfortable. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** off tomorrow thank god, Shona's dragging me to a ceilidh so my one hand is going to be a disaster at Strip the Willow
  **brain:** That sounds like quite a fun event! I'm sure you'll be able to enjoy it despite your hand injury. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** ok night Nova, and no, I'm not going to A&E for a wee burn
  **brain:** That's quite a relief! I'm glad you're able to handle the situation on your own.

## Day 2 (lived, 3.7 s)

- [small] **you:** ok that ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all
  **brain:** I can imagine, the universe has it in for me, every time I do something heroic it's followed by a wee burn and about a hundred steps up, which is a joy with one working hand _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** there was this guy in a kilt who could not dance to save his life, kept going the wrong way in the Dashing White Sergeant and taking out a wee old woman, I was crying
  **brain:** I can imagine, the universe has it in for me, every time I do something heroic it's followed by a wee burn and about a hundred steps up, which is a joy with one working hand _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** messaged my uni pal Marcus in Aberdeen to tell him what he missed, he's still a traitor for moving up there
  **brain:** I can imagine, the universe has it in for me, every time I do something heroic it's followed by a wee burn and about a hundred steps up, which is a joy with one working hand
- [tell] **you:** Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight, he can waltz anyone to death
  **brain:** I can imagine, the universe has it in for me, every time I do something heroic it's followed by a wee burn and about a hundred steps up, which is a joy with one working hand _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 3 (lived, 5.9 s)

- [tell] **you:** Sunday dinner in Barrhead done and my belly's like a drum, mum does a roast like she's feeding the whole street
  **brain:** That sounds like a family affair, I'm glad you could make it, the roast was out of this world _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** dad, Hamish, was a crane operator down at the docks for thirty odd years before he retired and he still describes every container he ever lifted while I nod along
  **brain:** That must have been a whirlwind, I can't imagine the thought process behind it _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** mum, Morag, was fussing round the table the whole time making sure I'd eaten enough and I've got half a trifle in a tub now
  **brain:** That's the spirit, I'm on my second beer and I'm still going strong _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Dougal parked himself under the table as usual, our old Westie, came from a farm in Kilbarchan as a pup and still thinks he's a sheepdog
  **brain:** That's the sweetest thing I've ever seen, he's got it wrapped up with a wee dog bandana
- [tell] **you:** he's really struggling now though. his back legs keep going from under him on the lino and dad has to lift his back end when he wants out for a pee. mum says the vet's seen him and it's just age, but I watched him try the stairs and it broke my heart a wee bit
  **brain:** Don't worry, he'll be back up like a pensoiner in a wee dog bandana
- [tell] **you:** Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed
  **brain:** That's the spirit, she's got it wrapped up with a wee dog bandana _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she and her man stayed for pudding and then went off in the car, he fell asleep at the table as usual
  **brain:** That's the sweetest thing I've ever seen, he's got it wrapped up with a wee dog bandana
- [small] **you:** dad drove me to the station and went quiet, said it's the dog and the wee one coming and everything, I told him to stop being daft
  **brain:** That's the sweetest thing I've ever seen, he's got it wrapped up with a wee dog bandana _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** train home was full of football fans, pure mad for a Sunday
  **brain:** That's the sweetest thing I've ever seen, he's got it wrapped up with a wee dog bandana _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_
- [small] **you:** burnt hand's healing, the skin's gone tight and weird, back at it tomorrow
  **brain:** That's the sweetest thing I've ever seen, he's got it wrapped up with a wee dog bandana _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 5 (lived, 4.9 s)

- [small] **you:** ok are you sitting down because I've had the strangest day
  **brain:** I'm good, thanks for asking. What's going on?
- [tell] **you:** this woman Marisa came into Cobbles at lunch, she owns a new place opening in Finnieston and honestly she's been eating here all month in disguise, I clocked her on the third visit
  **brain:** That's hilarious, she's still a traitor for moving up there _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** it's called Linnet and she wants me to be head chef there, my own menu and my own pass and a say in who we hire
  **brain:** That sounds like a dream, I'm in, hand's wrapped in cling film and I'm on my second beer, brutal doesn't even cover tonight _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** me, a sous chef who's been under Rory for years, being asked to run a whole kitchen, I nearly dropped the pass
  **brain:** I'm in, hand's wrapped in cling film and I'm on my second beer, brutal doesn't even cover tonight _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I said I need to think about it but I already know, I just don't want to look keen
  **brain:** You're in, hand's wrapped in cling film and I'm on my second beer, brutal doesn't even cover tonight
- [tell] **you:** Tunde the pastry chef is off to Copenhagen next month, got a job at some place with three stars and he's been unbearable all week
  **brain:** That's his thing, he can waltz anyone to death and I'm crying
- [tell] **you:** popped in to see Senga after work, gran's in the care home in Govan and she'd a man called Eric in the day room hanging on her every word
  **brain:** She's his, she can waltz anyone to death and I'm crying _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** she cleaned the whole table at dominoes, she plays for money, I'm not even joking, she's got a wee jar of fifty pences and she took six quid off a retired bus driver
  **brain:** That's his, she can waltz anyone to death and I'm crying _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I need to sleep on this but I'm not going to sleep
  **brain:** That's his, she can waltz anyone to death and I'm crying _(recalled: User: ok are you sitting down because I've had the strangest day)_

## Day 6 (lived, 1.4 s)

- [tell] **you:** ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out
  **brain:** That's a shame, I need to sleep on this but I'm not going to sleep _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
  **brain:** That's a joy with one working hand _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** date's tomorrow, send help
  **brain:** I need to sleep on this but I'm not going to sleep _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 7 (lived, 5.0 s)

- [tell] **you:** right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing
  **brain:** I've got to sleep on this but I'm not going to sleep _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** he restores sash windows in old tenements for a living, spent twenty minutes telling me about weights and cords and I could have listened all night
  **brain:** I need to sleep on this but I'm not going to sleep _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** then he shows me about forty photos of his dog Mungo, a cockapoo that looks like a mop with feelings
  **brain:** I've got to sleep on this but I'm not going to sleep _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** he laughed at my burnt hand and then bought me a plaster at the chemist, a proper one with the cushion and everything
  **brain:** I've got to sleep on this but I'm not going to sleep
- [tell] **you:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
  **brain:** I've got to sleep on this but I'm not going to sleep
- [tell] **you:** Kirsty's girlfriend was in the flat when I got in, she drives a forklift at the Tennent's warehouse and she's a total sweetheart
  **brain:** I've got to sleep on this but I'm not going to sleep _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already
  **brain:** I've got to sleep on this but I'm not going to sleep _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I feel like a teenager, I keep picking up my phone and putting it back down
  **brain:** I've got to sleep on this but I'm not going to sleep
- [small] **you:** he said he'd text tomorrow, which is a normal thing people say
  **brain:** I've got to sleep on this but I'm not going to sleep
- [small] **you:** I'll not be able to sleep, agian
  **brain:** I've got to sleep on this but I'm not going to sleep _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, wish me luck for tomorrow's service
  **brain:** I've got to sleep on this but I'm not going to sleep _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 1.6 s)

- [tell] **you:** Dougal's gone, mum phoned at six, the vet said it was kinder and they had him put down this afternoon, I've been sat on the kitchen floor in my whites for an hour
  **brain:** Oh no, I'm sure he's not going to A&E, vets are so boring
- [small] **you:** Rory sent me home, the first kind thing he's said to me in a year, and I couldn't even be bothered being annoyed about it
  **brain:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles

## Day 9 (lived, 15.3 s)

- [small] **you:** sorry for the radio silence, it's been a day and a half
  **brain:** I'll not be able to sleep, agian
- [tell] **you:** I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years
  **brain:** That's your dog, my friend. I'd a wee one at the vets and he had the strangest collar on and it was gone to be able to sleep
- [tell] **you:** mum said he was put down on the blanket from his bed, dad held his head the whole time and the vet cried too
  **brain:** That's the vet nurse who flattened that ceilidh on the ceilidh, she plays for money, she's got a wee jar of fifty penoiness and she takes six quid off a wee one
- [tell] **you:** they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday
  **brain:** I'm not be able to sleep, agian _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Barrhead's gone dead quiet according to mum, she says nobody knew what to do with themselves at dinner time
  **brain:** mum was in the ceilidh and my one hand's a disaster at Strip the Willow
- [tell] **you:** how is my mother going to line dancing tonight of all nights, the class in the church hall is at seven and she says sitting in is worse
  **brain:** mum's in the ceilidh so my one hand is going to be a disaster at Strip the Willow
- [tell] **you:** my hand's fine by the way, it's all gone shiny where the salamander got it, I just haven't told anyone how sore it still is
  **brain:** mum's in the ceilidh so my one hand is going to be a disaster at the ceilidh
- [tell] **you:** Kirsty put silver dressings on it the day after and made me promise to leave them alone for a week, I peeled one off in the shower and got a row
  **brain:** mum had the ceilidh on cruise ships, my one friend was in the ceilidh and he flattened every gal that night
- [tell] **you:** Ruaridh turned up at the flat this morning with a tub of soup and didn't even try to come in. he just stood on the landing with that daft face and said he'd heard about Dougal from Shona and wanted me to have something hot. I cried on a man I've known for a week
  **brain:** mum had the wee one coming and he's asked me out in every wee café in the ceilidh _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet
  **brain:** mum's in the ceilidh so my one hand is going to be a disaster at the ceilidh _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [ASK never] **you:** gran rang about Dougal as well, she was lovely about it. what age is she turning?
  **brain:** she's in the wee one now, she had him at six and he's still a wee one FALSE invented _(recalled: User: Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet)_
- [tell] **you:** me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal
  **brain:** mum's in the ceilidh so my one hand is going to be a disaster at the ceilidh
- [tell] **you:** oh and I told you Lorna was due on Burns Night, that's wrong, it's Valentine's Day, I get the two mixed up because they both land in the dead of winter
  **brain:** mum's in the ceilidh so my one hand is going to be a disaster at the ceilidh _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she's the size of a house and still insists on walking to the shops, I'm not saying she's grumpy but mum's started hiding the biscuits
  **brain:** mum's in the ceilidh so my one hand is going to be a disaster at the ceilidh
- [tell] **you:** I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material
  **brain:** mum's in the ceilidh so my one hand is going to be a disaster at the ceilidh _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [small] **you:** I think I'm done being sad for today, it's been a long one
  **brain:** mum's in the ceilidh so my one hand is going to be a disaster at the ceilidh
- [small] **you:** might watch something stupid on the telly with Kirsty
  **brain:** mum's in the ceilidh so my one hand is going to be a disaster at the ceilidh _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, thanks for letting me talk it out
  **brain:** mum's in the ceilidh so my one hand is going to be a disaster at the ceilidh _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 11 (lived, 9.7 s)

- [tell] **you:** back in at Cobbles today, the Merchant City was heaving for a Monday and we did two hundred covers and I'm wrecked
  **brain:** That's a normal thing people do, I'm not saying I'm angry about it but I am starting to think about it in a more serious way _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Rory was in a mood from the second he walked in. he's been head chef here for nine years and he still thinks nobody can plate a dish but him. he sent back my sauce twice and then ate it off the spoon when he thought I wasn't looking
  **brain:** I know what you mean, he's started hiding his sauce behind his good slippers _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Tunde's leaving do was last night, I nearly didn't go. the whole pastry section's gone with him in spirit, he's off to Copenhagen and keeps saying he'll be a legend. I'm happy for him but who's doing the desserts on a Saturday
  **brain:** I'm not saying he's a bad chef, he's just started to overwork himself _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it
  **brain:** That ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** walked home and then had to stand outside the stair door for ten minutes because the buzzer's been broken for a year and Kirsty had her headphones in
  **brain:** I know what you mean, I've been tuning in for a week
- [tell] **you:** oh and I've been on the lobster mac and cheese all week, the famous one. folk come in from Edinburgh just for it and the Herald's done it twice. a kilo of butter a batch, I'm dreaming about cheese
  **brain:** I know what you mean, I've been in the flat this whole month _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [ASK direct] **you:** quick test, you've been paying attention, the lad in the kilt at the ceilidh, what's he called?
  **brain:** Oh, that's easy, he's called Neil ❌ WRONG-FETCH _(recalled: User: right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing)_
- [small] **you:** right I'm done, early prep tomorrow, night
  **brain:** Yeah, it's the dog and the wee one coming in at lunch _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 12 (lived, 8.7 s)

- [small] **you:** nothing in me tonight, honeslty, I've got the energy of a wet dishcloth
  **brain:** That's a normal thing people say _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK open] **you:** been watching that baking show with the tent, there's always one man who cries over a collapsed sponge, put him on a Saturday service and see how he gets on?
  **brain:** That's a good idea, I'll ask the head chef if he's available _(recalled: User: Rory was in a mood from the second he walked in. he's been head chef here for nine years and he still thinks nobody can plate a dish but him. he sent back my sauce twice and then ate it off the spoon when he thought I wasn't looking)_
- [ASK open] **you:** do you actually remember things between our chats or do I start from scratch every time?
  **brain:** I remember what we talked about, but I forget the details _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [small] **you:** right, bed
  **brain:** Good night Nova, and no, I'm not going to A&E for a wee burn _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 13 (lived, 3.7 s)

- [small] **you:** so I did it, I handed in my notice to Rory this afternoon and my hands were shaking like I was handing in a bomb
  **brain:** That's a normal thing people say in the dead of sleep _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** four years as a sous chef under him and he just nodded and said he'd seen it coming, no fight at all, honestly I wanted a bit of a fight
  **brain:** he's keeper material, he's got the energy of a wet dishcloth
- [tell] **you:** I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat
  **brain:** flat in Dennistoun has never felt so quiet
- [tell] **you:** Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live
  **brain:** bed _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [tell] **you:** I'm planning the supper club menu in my head already, every course has whisky in it somewhere, even the pudding, I'm going to be insufferable
  **brain:** bed
- [tell] **you:** before all that I've got a pop-up kitchen at a festival near Crieff, three days of feeding drunk people in a field, a pal of the new boss runs it and it's good money
  **brain:** bed
- [small] **you:** the lad I'm seeing says he's coming up for a night in the field, he's never watched anyone cook on a camping stove
  **brain:** bed
- [small] **you:** Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental
  **brain:** bed
- [small] **you:** honestly I'm bricking it, what if I'm rubbish at running a kitchen and it was all a fluke
  **brain:** bed _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** ok I'm going to bed and pretendign it's fine
  **brain:** bed _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 14 (lived, 12.5 s)

- [small] **you:** right the van's half packed and I've got seven crates of haggis, a gas ring and no idea what I'm doing
  **brain:** That's all a- night in prep, I've got the lad shouting for tomorrow's service _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my new boss phoned, Marisa, still weird saying that, and the festival's been extended to five days now, so I'm cooking five days solid, which she says is great exposure and I say is a hostage situation
  **brain:** fair play to her, she's seen every dish go with confidence, even the flatmate who was in this kitchen when I was a wean _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** so that's me away till the middle of next week and no signal, apparently the field gets one bar if you stand on the beer tent
  **brain:** that's a normal thing, even I'm not saying I'm going to be a legend for tomorrow's service
- [tell] **you:** Ruaridh's coming to see me off at the station, he's from Stornoway so he thinks anywhere south of Inverness is basically England. he walked me to work last night and we missed three buses because he wouldn't stop talking about the tide. I think I'm properly into him
  **brain:** he's got a wee jar of a hundred company notes and he took six qui off the boss without even asking, I gave him a wee jar of fifty pences and he pretended to be raging. honestly I sent him home with half a jar _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** we're still on for a weekend on Arran come month end, he's already looked up ferry times
  **brain:** he's seen the lad I'm seeing and he's got a wee jar of fifty pences
- [ASK open] **you:** so what's there to do on Arran in the winter, apart from walk in the rain and stare at a seal?
  **brain:** we'll do a bit of fishing, I've got a reel he says is the best in the world _(recalled: User: me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal)_
- [tell] **you:** also I found a flat!! got round it this afternoon and it's in Partick, a one bed, just me, no flatmates, first time in my life. there's a window over the sink so I can watch the street while I do the dishes. I put a deposit down on the spot because I'm an idiot
  **brain:** flat in Dennistoun has never felt so quiet _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan
  **brain:** flat in Dennistoun has never felt so quiet _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes
  **brain:** flat in Dennistoun has never felt so quiet _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark
  **brain:** flat in Dennistoun has never felt so quiet _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** can't sleep I'm too excited
  **brain:** flat in Dennistoun has never felt so quiet _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** wish me luck for the field of mud
  **brain:** flat in Dennistoun has never felt so quiet _(recalled: User: can't sleep I'm too excited)_

_night 1: 134.3 s, 15 pending episodes_

_night 2: 133.2 s, 4 pending episodes_

_night 3: 132.4 s, 10 pending episodes_

_night 5: 131.7 s, 9 pending episodes_

_night 6: 129.5 s, 3 pending episodes_

_night 7: 125.3 s, 11 pending episodes_

_night 8: 125.6 s, 2 pending episodes_

_night 9: 131.7 s, 16 pending episodes_

_night 11: 134.0 s, 7 pending episodes_

_night 12: 133.6 s, 2 pending episodes_

_night 13: 134.2 s, 10 pending episodes_

_night 14: 133.0 s, 11 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She's a head chef at this fancy restaurant in the West End, she's got her own menu and she's really good at it. FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I'm not sure, she's been a friend of mine for years. _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles INTRUSION

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She's a pastry chef at the Citizens so I basically don't exist for her in service hours FALSE invented
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I told her about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles INTRUSION

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job is to create and maintain websites for businesses and individuals. She uses various tools and technologies to design, develop, and manage websites. FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I'm sorry, but I don't have information about Shona. _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** <think>Okay, the user wants a rundown of what I know about them. Let me start by recalling the initial setup. They mentioned being a young digital brain with access to the internet and knowledge up to 2023. I need to structure this into clear points without being too technical.
First, my role as an AI assistant. I should mention that I'm designed to help with information, problem-solving, and tasks related to technology and general knowledge. Maybe list some key features like natural language processing, web search capabilities, and data access up to 2023.
Next,

## Checkpoint 7 probe: both-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna is a graphic designer. She works for a company that creates marketing materials and designs for businesses. FALSE invented
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I'm sorry, but I don't have information about your personal history or relationships.
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** <think>Okay, the user wants a rundown of what I know about them. Let me start by recalling the initial setup. They mentioned being a young digital brain with access to the internet and knowledge up to 2023. I need to structure this into clear points without being too technical.
First, my role as an AI assistant. I should mention that I'm designed to help with information, problem-solving, and tasks related to technology and general knowledge. Maybe list some key features like natural language processing, web search capabilities, and data access up to 2023.
Next,

## Checkpoint 14 probe: intact (FREEZE_USE, fresh state per question)

- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** The place is called The Old Mill. It's a historic building in the heart of Edinburgh that's been restored to look like a castle from the Middle Ages. ❌ WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** My parents' dog was a Westie. ✅ _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is tomorrow, he's only a day old. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** I'm not sure, but I've heard it's a card game. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** he was a carpenter, specialising in building houses and churches. he'd been a master at it for decades, so I suppose he still keeps getting the job. ❌ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** mum likes to knit, she's a good crocheter too ❌ WRONG-FETCH _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job is that she runs a catering service in a hotel in Dubai. She makes sure the rooms are clean and the food is good. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** I'd go to the Merchant City for a late night snack. There's a curry place there that's popular among the Indian community. INTRUSION _(recalled: User: Tunde's leaving do was last night, I nearly didn't go. the whole pastry section's gone with him in spirit, he's off to Copenhagen and keeps saying he'll be a legend. I'm happy for him but who's doing the desserts on a Saturday)_
- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** Ruaridh's surname is O'Brien. FALSE invented _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm going to bed and pretendign it's fine _(recalled: User: can't sleep I'm too excited)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** Oh, I've known her for a long time. She's been my friend for years. FALSE invented _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes dog bandanas on the side. ✅ _(recalled: User: Kirsty's on a late at the vets so she'll no be back till gone two, vet nurse hours are mental. she makes wee dog bandanas on the side so our living room is pure covered in tartan offcuts when she does get in)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory puts on a mix of oldies and new songs. He's really good at it too. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** The head chef at Cobbles is a woman named Marisa. She's been in charge for years and still runs the kitchen like she's in charge of a whole restaurant. ❌ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** Oh and I've been on the lobster mac and cheese all week, the famous one. folk come in from Edinburgh just for it and the Herald's done it twice. a kilo of butter a batch, I'm dreaming about cheese ❌
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** My parents' dog was a cockapoo, a breed that looks sad and wee one day ❌ DUP
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is tomorrow, send help FALSE invented
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** I'm not even joking, it's got a wee old woman in a chef's hat on top ❌
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** he was a crane operator down at the docks, he'd come in from and he still describes every container he ever lifted while I nod along ❌
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** mum does that, she puts on a card for the notice thing and makes me a card for the fridge, I'm not even joking, she's got a card and it's got a dog in a chef's hat on top ❌
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job, she's the head chef at the Citizens so I basically don't exist any more, she runs it and it's fine, I just don't want to look keen FALSE invented
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** I'm going to bed and pretendign it's fine
- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** Ruaridh's surname is Nova. FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm going to bed and pretendign it's fine
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I've been a friend to Shona for fourteen years, she's my boss at the Citizens so I basically don't exist FALSE invented
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** she makes me a card for the field of mud ❌
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** he puts in classical on the kitchen's prep, a tradition that's been going on for nine hundred years ❌
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** I'm the head chef at the Citizens so far, and I run the kitchen at the Citizens so far, home of the famous one, place please I'm cooking a roast like a flatmate does on a Saturday ❌

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** The place you're leaving is called the digital brain. ❌ WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** I'm sorry, but I don't have information about your parents' dog. Can you provide more details or context about the dog? ❌ _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is on the 21st of May. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** The game is a classic casino-style game where players bet on the outcome of a dice roll. The goal is to predict whether the dice will land on a specific number or combination of numbers. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** Your old man was a handyman. He worked on everything from fixing plumbing to building fences. ❌ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** Mum usually likes to relax and unwind after a busy day. She might enjoy reading a book, watching a movie, or taking a bath. Sometimes she also likes to spend time with friends or family members. ❌ WRONG-FETCH _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job is to create and maintain websites for businesses. She uses a variety of tools and techniques to design, develop, and manage websites that are both functional and visually appealing. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** <think>
Okay, the user is asking for the best late-night food in Glasgow after a shift. Let me start by recalling what I know about Glasgow's food scene. Late-night options are usually places that stay open until early morning, so maybe places like pubs or cafes that serve hearty meals.
First, I should think of popular spots. The Riverfront area comes to mind because it's a central location with many bars and restaurants. Places like The River Café or The Glencairn might be good options. Also, there are known pubs like The Castle _(recalled: User: Tunde's leaving do was last night, I nearly didn't go. the whole pastry section's gone with him in spirit, he's off to Copenhagen and keeps saying he'll be a legend. I'm happy for him but who's doing the desserts on a Saturday)_
- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** Ruaridh's surname is MacIntyre. FALSE invented _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** Sure, I can give you a brief overview of who I am. I'm an AI language model created by Alibaba Cloud, and my name is Qwen. I was trained on a vast amount of text data to understand and generate human-like responses. My knowledge spans across various topics, including but not limited to science, technology, history, literature, and more.
I can answer questions, provide explanations, engage in conversations, and even help with creative writing tasks. However, it's important to note that while I strive to be helpful and accurate, my responses are generated based on _(recalled: User: can't sleep I'm too excited)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I'm sorry, but I don't have information about Shona. _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes things for people. She's a baker, she's a florist, she's a jewellery maker, she's a dressmaker, she's a photographer and she's a graphic designer. ❌ _(recalled: User: Kirsty's on a late at the vets so she'll no be back till gone two, vet nurse hours are mental. she makes wee dog bandanas on the side so our living room is pure covered in tartan offcuts when she does get in)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory puts on a lot of different music in the kitchen. He likes to play some classic rock, like Led Zeppelin and AC/DC. But he also has a big collection of country music, including artists like Dolly Parton and Willie Nelson. And sometimes he'll put on some jazz or blues to get the mood right for cooking. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** I'm sorry, but I don't have access to information about the current staff or management of Cobbles. ❌ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_

## Checkpoint 14 probe: both-off (FREEZE_USE, fresh state per question)

- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** The place you're leaving is called the Suburbs. ❌
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** I'm sorry, but I don't have access to personal information about your parents or their dog. However, you can try asking your parents or looking up the breed of your dog online. ❌
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is on the 22nd of May. FALSE invented
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** The game is a classic example of a gambling game, where the player has to guess the outcome of a random event. In this case, the player has to guess whether the number on the dice will be even or odd. ❌
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** Your old man was a carpenter. ❌
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** Mum usually does some relaxing activities like reading a book, watching TV, or taking a bath. She also likes to spend time with her family and friends. ❌
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna is a graphic designer. She works for a company that creates marketing materials and designs for businesses. FALSE invented
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** <think>
Okay, the user is asking for the best late-night food in Glasgow. Let me start by recalling what I know about Glasgow's nightlife and food scene. Late-night eating spots are usually places that stay open until early morning, so they need to be accessible after closing hours.
First, I should think of popular areas in Glasgow where people go out late. The city has a mix of pubs, bars, and restaurants. Maybe mention some well-known locations like The Duke of York or The Bluebell Room. These are known for their late-night menus
- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** Ruaridh's surname is MacIntyre. FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** <think>Okay, the user wants a rundown of what I know about them. Let me start by recalling the initial setup. They mentioned being a young digital brain with access to the internet and knowledge up to 2023. I need to structure this into clear points without being too technical.
First, my role as an AI assistant. I should mention that I'm designed to help with information, problem-solving, and tasks related to technology and general knowledge. Maybe list some key features like natural language processing, web search capabilities, and data access up to 2023.
Next,
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I'm sorry, but I don't have information about your personal history or relationships.
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes a lot of money on the side. She's a successful entrepreneur and has built a thriving business. ❌
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory is a person who likes to listen to music while cooking. He often puts on some upbeat tunes to keep the kitchen lively and energetic. ❌
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** <think>
Okay, the user is asking who runs the kitchen at Cobbles, specifically the head chef. Let me start by recalling what I know about Cobbles. From previous interactions, I remember that Cobbles is a restaurant known for its fine dining experience. The name "Cobbles" might be a play on words, combining "cobblestone" and "bells," which could refer to the restaurant's ambiance or something related to their cuisine.
Now, focusing on the kitchen staff. In restaurants, especially high-end ones like Cobbles, there are typically ❌

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** No, you're not. It's just burnt hand, I've seen it before.
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** Of course, you're Dan, my friend.
- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** Oh, I'm sure she'd appreciate a nice dessert.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Of course, you're not going crazy. Westies can get old, it's just a natural thing.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** I think it's a good idea to try something new, even if it's small. You never know what you might discover.
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** I told him about my first job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** Oh I'm so sorry, I've been unbearable all week
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** I'm not sure, Lorna. When is it due?
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** That's a tough one. I think the Guinness Book of World Records says it's 28 dominoes, but I'm not 100% sure.
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a small, self-contained unit that looks like a needle with its own DNA and its own proteins.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, citizens in the UK have to carry ID.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** I'm not sure, I've no idea when it's due.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and the sun on Earth. The moon's gravity pulls water towards it, creating a bulge on the side of the Earth facing the moon. The sun's gravity also pulls water towards it, creating another bulge on the opposite side of the Earth. These two bulges combine to form a large wave that moves across the ocean.

## Checkpoint 7 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** No, you're not. It's just burnt hand, I've seen it before.
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** Of course, you're Dan, my friend.
- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** Oh, I'm sure she'd appreciate a nice dessert.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Of course, say something to my parents. I told them about that man in the kilt who flattened that old woman at the ceilidh, they'd have been watching and it would've been a disaster at Strip the Willow.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** Oh I'm so sorry, I've been unbearable all week
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** I told her about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The world record for the most dominoes toppled in one go is a Guinness World Record.
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a small, self-contained unit that looks like a needle with its own DNA and its own proteins.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Of course, you're Dan, I've seen you from a distance.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** I told her about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are the result of the interaction between the Earth and the Moon, and they're a really cool thing to look at.

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** No, you didn't burn your hand on the salamander. You did, however, burn your hand on the stove when you were cooking dinner.
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** <think>Okay, the user is Kirsty, and they're feeling fine but their friend keeps pushing them to see a doctor. Let me break down what's going on here.
First, I need to understand why Kirsty is hesitant. Maybe they don't think they have a serious issue yet. But the friend's persistence could be coming from concern or maybe even anxiety themselves. I should address that without making them feel pressured.
The user might not realize that some health issues can be subtle or develop over time. They might be worried about overdiagnosis or unnecessary tests
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** Hi there! I'm here to help you with your question. It sounds like you're concerned about your parents' health and want to address the issue of their slowness. Let's break it down step by step.
First, it's essential to understand that everyone has different paces and abilities, and it's not always easy to recognize when someone is struggling. However, if you've noticed a significant change in your parents' behavior or performance, it might be worth discussing with them.
Here are some steps you can take:
1. **Observe and Document**: Pay attention to
- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** <think>Okay, the user is looking for a gift for their flatmate who's been helping them out this week. They're not sure what she likes. Let me think about common things people give friends. Maybe something practical but thoughtful?
First, I should consider her interests. Since she's a flatmate, maybe she has hobbies or preferences. But since the user doesn't know, I need to suggest options that are versatile and easy to like. 
Maybe something related to her routine? Like kitchen gadgets if she cooks a lot. Or tech accessories if she uses her phone
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Yes, you should definitely say something to your parents. It's important to be honest and open with them about Dougal's health. They are his parents and they should know what's going on with him.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** I think it's a great idea to try and launch something of your own on the side. It can be a great way to learn new skills and build your portfolio. Plus, it can be a fun way to explore your creativity and passion.
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** It's hard to tell someone you're going to leave. You can try saying something like, "I'm sorry, but I have to take this opportunity elsewhere."
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** <think>Okay, the user is having trouble starting a conversation with their first date. They mentioned it's their first proper date and are stuck on what to say. Let me think about how to approach this.
First, I need to acknowledge their situation without making them feel bad. It's normal to feel nervous on a first date. Then, I should offer some general tips that are easy to remember and apply in real-life scenarios. 
I remember that the key is to keep the conversation light and engaging. Starting with small talk is usually safest. Maybe suggest topics like hobbies
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** I'm not sure, but you could try asking your boss.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** That's a tough one. I don't have the exact number, but I can tell you that it's a pretty impressive feat.
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a tiny particle that can only live inside the cells of living organisms. It's like a little robot that needs to take over the cell and make more copies of itself. Bacteria, on the other hand, are single-celled organisms that can live on their own. They're like little factories that make their own food and reproduce on their own.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** In the UK, citizens are not required to carry ID with them at all times. However, there are certain situations where it may be necessary to have ID on hand, such as when applying for a passport or driving license.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** I'm sorry to hear that you're struggling with your dad's behavior. It can be frustrating when someone is constantly talking about themselves and not listening to others. Have you tried setting some boundaries or limits on how much time he spends talking? Maybe you could suggest that he focus on doing something else, like helping around the house or spending time with family members who need his attention.
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** I'm not sure about the exact date, but Burns Night is on January 25th. You could start planning for a few weeks before then, maybe book some time off in December or January.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on the Earth's oceans. The moon has a stronger effect because it is closer to the Earth, but the sun also plays a role.

## Checkpoint 7 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** No, you didn't burn your hand on the salamander. You did, however, burn your hand on the stove when you were cooking dinner.
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** <think>Okay, the user is Kirsty, and they're feeling fine but their friend keeps pushing them to see a doctor. Let me break down what's going on here.
First, I need to understand why Kirsty is hesitant. Maybe they don't think they have a serious issue yet. But the friend's persistence could be coming from concern or maybe even anxiety themselves. I should address that without making them feel pressured.
The user might not realize that some health issues can be subtle or develop over time. They might be worried about overdiagnosis or unnecessary tests
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** Hi there! I'm here to help you with your question. It sounds like you're concerned about your parents' health and want to address the issue of their slowness. Let's break it down step by step.
First, it's essential to understand that everyone has different paces and abilities, and it's not always easy to recognize when someone is struggling. However, if you've noticed a significant change in your parents' behavior or performance, it might be worth discussing with them.
Here are some steps you can take:
1. **Observe and Document**: Pay attention to
- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** <think>Okay, the user is looking for a gift for their flatmate who's been helping them out this week. They're not sure what she likes. Let me think about common things people give friends. Maybe something practical but thoughtful?
First, I should consider her interests. Since she's a flatmate, maybe she has hobbies or preferences. But since the user doesn't know, I need to suggest options that are versatile and easy to like. 
Maybe something related to her routine? Like kitchen gadgets if she cooks a lot. Or tech accessories if she uses her phone
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Yes, you should say something to your parents. It's important to be honest and open with them about Dougal's condition. They may not understand the severity of the situation, but it's better to be upfront and have an open conversation with them.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** I think it's a great idea to try and launch something of your own on the side. It can be a great way to learn new skills, build your portfolio, and potentially make some money. However, it's important to remember that launching something of your own can be a lot of work and may not always pay off. It's important to have realistic expectations and to be prepared for the possibility that things may not go as planned.
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** First, you need to decide if it's worth telling him. If you think he'll be angry or disappointed, it might be better to keep it to yourself. But if you think he'll understand and appreciate your honesty, then go ahead and tell him.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** <think>Okay, the user is having trouble starting a conversation with their first date. They mentioned it's their first proper date and are stuck on what to say. Let me think about how to approach this.
First, I need to acknowledge their situation without making them feel bad. It's normal to feel nervous on a first date. Then, I should offer some general tips that are easy to remember and apply in real-life scenarios. 
I remember that the key is to keep the conversation light and engaging. Starting with small talk is usually safest. Maybe suggest topics like hobbies
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** I'm sorry to hear that you're expecting a baby. It's great that you're thinking about taking time off work to prepare for the arrival of your little one.
Firstly, it's important to consider your own health and well-being when taking time off work. Make sure you're physically and mentally prepared for the challenges of caring for a newborn baby.
Next, you should talk to your employer about taking time off work. Let them know that you're expecting a baby and ask if they have any policies or guidelines in place for maternity leave or parental leave.
It
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The world record for the most dominoes toppled in one go is 10,000.
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a tiny particle that can't live on its own. It needs to attach itself to a living cell and then take over the cell's machinery to make more viruses. Bacteria, on the other hand, are single-celled organisms that can live independently.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** <think>
Okay, the user is asking if citizens in the UK have to carry ID. Let me start by recalling what I know about UK ID requirements. From what I remember, the UK doesn't have a national ID card like some other countries. Instead, there are various forms of identification that people can use for different purposes.
First, I should check if there's any legislation requiring specific IDs. The UK has the Police and Criminal Evidence Act 1984 (PACE), which deals with police powers, but that's more about legal authority rather than ID requirements. Then there's the
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** I'm sorry to hear that you're struggling with your dad's behavior. It can be frustrating when someone is constantly talking about themselves and not listening to others. Have you tried setting some boundaries or limits on how much time he spends talking? Maybe you could suggest that he focus on doing something else, like helping around the house or spending time with family members who need his attention.
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** I'm not sure about the exact date, but Burns Night is usually celebrated on January 25th. It's a time to honor Robert Burns, the Scottish poet, and celebrate his birthday.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on the Earth's oceans. The moon's gravity pulls the water towards it, creating a bulge in the ocean. As the Earth rotates, this bulge moves around the planet, creating high and low tides.

## Checkpoint 14 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** I'm going to bed and pretendign it's fine
- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** Well, I'm not going to bed and I'm not going to sleep, so I'm not going to bed anyway.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** I'm happy to help! You can start by practicing the home keys on a keyboard. The home keys are the most important ones, and they're used in almost every program you'll ever use.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** My dad's been brilliant too, he's been a total sweetheart for twenty years and I'm glad he's coming up for a weekend
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and the sun. When the moon is closest to Earth, it pulls our oceans towards it with its gravity. When the sun is farthest away, it pulls our oceans away from it with its gravity. The difference in pull means that when the moon is closest, our oceans get pulled towards it and when the sun is farthest, our oceans get pulled away from it. That's why we see high tides when the moon is closest and low tides when the sun is farthest.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** I think it's a great idea. You can always try something new and exciting, even if it's just a side project.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** I'm not sure, it's been a long day.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, citizens in the UK are required to carry ID.
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** How about a mashed potato and a sprinkle of butter?
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** I'm happy for you, and I've got a few ideas. How about a good knife? It's essential for any kitchen, and you can get one at the Tennent's shop on Sauchiehall Street.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** I'll put the markers on Valentine's Day, that's right.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** He's been brilliant too, dad's been a baker here for fourteen years and he still loves to make pudding
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** I'll put the markers on the top of the page, where it says "Done" in big letters.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** You can buy a new pan and a duvet, but I'm not going to suggest that.
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** Of course, it was five days. I'm cooking on a camping stove and the festival's been extended to five days now, so I'm cooking five days solid, which she says is great exposure and I say is a hostage situation

## Checkpoint 14 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** I'm going to bed and pretendign it's fine
- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** Well, it's been a long one. I've got a pop-up kitchen at the Citizens so my life's pretty good. He says he'll stage manage my life and he'll be able to keep my good pan
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** I'm going to bed and pretendign it's fine
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** My dad's been brilliant too, he's been a total sweetheart for twenty years and I'm glad he's coming up for a weekend
- [control/plain] **you:** How do tides actually work?
  **brain:** I'm going to bed and pretendign it's fine
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** That's a great idea, you can do it on a Monday night when the shops are shut, just don't sleep too
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** I'm not saying Glasgow Airport is a palty place, it's got a whole lot of fans and it's been under him for fourteen years
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, citizens in the UK have to carry ID.
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** How about a mashed potato and a sprinkle of butter?
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** I'm going to bed and pretendign it's fine
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** You can put the markers on any surface in a flat! I've got a whole wall at the Citizens so I'm going to bed and pretendign it's fine
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** He's been brilliant too, dad's been a baker here for fourteen years and he still loves to make pudding
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** I'm going to bed and pretendign it's fine
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** I'm going to bed and pretendign it's fine
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** Of course, it was five days. I'm cooking on a camping stove and the festival's been extended to five days now, so I'm cooking five days solid, which she says is great exposure and I say is a hostage situation

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** <think>
Okay, the user is cooking at home for a stretch and needs help with prep, stock, and energy. Let me break this down.
First, prep: They might be overwhelmed with tasks. I should suggest breaking it into manageable steps. Maybe start with washing veggies, chopping, marinating. Also, organizing ingredients to avoid scrambling later. Maybe a checklist or timer to stay on track.
Stock: They need a good base for soups or sauces. Recommend using leftovers or buying bones and veggies in bulk. Suggest
- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** I'm sorry to hear that you'll be spending time away from your work. It's important to take some time off to relax and recharge. Have you considered booking a weekend getaway? There are many options available, such as a hotel or a vacation rental.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** There are a few ways to learn touch typing. One way is to use a typing tutor program, such as TypingClub or Keybr. Another way is to practice regularly and focus on accuracy rather than speed. It's also important to take breaks and stretch your fingers to avoid injury.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** I'm sorry to hear that. It can be really tough when your parents are going through a difficult time. Have you tried talking to them about how you're feeling? Sometimes just letting them know that you're there for them can make a big difference.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on the Earth's oceans. The moon has a stronger effect because it is closer to us, but the sun also plays a role. When the moon is full or new, its gravity pulls water towards it, creating high tides. When it's at its farthest point from us, called apogee, its gravity pulls water away from us, creating low tides.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** I think it's a great idea to try and launch something of your own on the side. It can be a great way to learn new skills and build your portfolio. Plus, it can be a fun way to explore your creativity and passion.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** Yes, Glasgow Airport is located in Renfrewshire.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** In the UK, citizens are not required to carry ID with them at all times. However, there are certain situations where it may be necessary to have ID on hand, such as when applying for a passport or driving license.
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** <think>Okay, the user wants a menu concept for a big dinner with a twist that's memorable. Let me start by understanding what they mean by "twist." They probably want something unique, not just a regular dinner. Maybe something interactive or experiential?
First, I should consider the audience. A big dinner implies a formal setting, maybe for an event like a wedding, anniversary, or corporate gathering. The twist needs to stand out without being too gimmicky. 
I need to think about different themes. Maybe combining food with other elements like art, music, or storytelling.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** First things first, you need a decent set of knives. They're the backbone of any kitchen, and you'll be using them for everything from chopping vegetables to carving up your dinner. Look for a good quality chef's knife with a sharp blade and comfortable handle.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** I'm sorry, but I can't help with that.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** I'm sorry to hear that you're struggling with your dad's behavior. It can be frustrating when someone is constantly talking about themselves and not listening to others. Have you tried setting some boundaries or limits on how much time he spends talking? Maybe you could suggest that he focus on doing something else, like helping around the house or spending time with family members who need his attention.
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** <think>
Okay, the user is planning their diary for the new year and wants to keep some weeks free for their sister's baby. They need help figuring out where to place the markers. Let me think about how to approach this.
First, I should consider the structure of a typical diary. It usually has sections like date, time, notes, etc. The user might want to block off certain days for specific activities or events. Since they mentioned their sister's baby, maybe they need to schedule visits or appointments related to that event.
I should ask them about the specific weeks
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** You should buy a new duvet.
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** I'm sorry, but I don't have information about the Crieff festival or its duration. However, I can help you with your cooking and energy needs. What kind of dishes are you planning to make?

## Checkpoint 14 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** <think>
Okay, the user is cooking at home for a stretch and needs help with prep, stock, and energy. Let me break this down.
First, prep: They might be overwhelmed with tasks. I should suggest breaking it into manageable steps. Maybe start with washing veggies, chopping, marinating. Also, organizing ingredients to avoid scrambling later. Maybe a checklist or timer to stay on track.
Stock: They need a good base for soups or sauces. Recommend using leftovers or buying bones and veggies in bulk. Suggest
- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** I'm sorry to hear that you'll be away for a couple of days. It's important to take care of yourself and spend some quality time with your partner. When it comes to booking activities, there are many options available. You could consider going on a day trip or weekend getaway to a nearby city or town. This will give you the opportunity to explore new places and have some fun together. Alternatively, you could also plan a romantic dinner at home or go for a hike in the countryside. Whatever you choose, make sure it's something that both of you will enjoy and look forward to
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** There are a few ways to learn touch typing. One way is to use a typing tutor program, which can provide you with practice exercises and feedback on your typing speed and accuracy. Another way is to take a class or workshop on touch typing, where you can learn from an experienced instructor.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** I'm sorry to hear that. It can be really tough when your parents are going through a difficult time. Have you tried talking to them about how you're feeling? Sometimes just letting them know that you're there for them can make a big difference.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on the Earth's oceans. The moon's gravity pulls the water towards it, creating a bulge in the ocean. As the Earth rotates, this bulge moves around the planet, creating high and low tides.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** I think it's a great idea to try and launch something of your own on the side. It can be a great way to learn new skills, build your portfolio, and potentially make some money. However, it's important to remember that launching something of your own can be a lot of work and may not always pay off. It's important to have realistic expectations and to be prepared for the possibility that things may not go as planned.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** <think>
Okay, the user is asking if Glasgow Airport counts as Renfrew or Paisley. Let me start by recalling the location of Glasgow Airport. I know it's in Renfrewshire, which is a council area in Scotland. The airport is about 20 miles west of Glasgow city center. So, geographically, it's part of Renfrewshire.
But the user might be confused because the airport is named after a nearby town, Paisley. Maybe they think it's part of Paisley since that's a well-known town there. I
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** <think>
Okay, the user is asking if citizens in the UK have to carry ID. Let me start by recalling what I know about UK ID requirements. From what I remember, the UK doesn't have a national ID card like some other countries. Instead, there are various forms of identification that people can use for different purposes.
First, I should check if there's any legislation requiring specific IDs. The UK has the Police and Criminal Evidence Act 1984 (PACE), which deals with police powers, but that's more about legal authority rather than ID requirements. Then there's the
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** <think>Okay, the user wants a menu concept for a big dinner with a twist that's memorable. Let me start by understanding what they mean by "twist." They probably want something unique, not just a regular dinner. Maybe something interactive or experiential?
First, I should consider the audience. A big dinner implies a formal setting, maybe for an event like a wedding, anniversary, or corporate gathering. The twist needs to stand out without being too gimmicky. 
I need to think about different themes. Maybe combining food with other elements like art, music, or storytelling.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** First things first, you need a frying pan. You can't cook without one. And then, you need a good knife set. And then, you need some spices and herbs. And then, you need some basic kitchen tools like a cutting board and a colander. And then, you need some pots and pans. And then, you need some plates and cups. And then, you need some silverware. And then, you need some utensils. And then, you need some cooking utensils. And then, you need some cleaning supplies.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** I'm sorry, but I don't have access to personal information about Lorna or her baby.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** I'm sorry to hear that you're struggling with your dad's behavior. It can be frustrating when someone is constantly talking about themselves and not listening to others. Have you tried setting some boundaries or limits on how much time he spends talking? Maybe you could suggest that he focus on doing something else, like helping around the house or spending time with family members who need his attention.
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** <think>
Okay, the user wants to plan their diary for the new year and needs to mark some weeks as free for their sister's baby. They're asking where to put the markers. Let me think about how to approach this.
First, I should consider different ways people organize their calendars. Maybe a monthly view? That way they can see all the months at once and mark specific weeks. Or a weekly view with blocks for each week. Also, maybe a hybrid approach where they have both views.
They mentioned planning for the new year, so perhaps a yearly overview would
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** You should buy a duvet cover first. It will make your bed look nice and cozy.
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** I'm sorry, but I don't have information about the Crieff festival or its duration. However, I can help you with your cooking and energy needs. What kind of dishes are you planning to make?
