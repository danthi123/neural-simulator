# life-long, L-dev-05, seed 42, 2026-12-26

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'intact-nogist', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 42, 'morning_gist': True}_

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

**LL-R at day 14** {'intact': '2/8', 'intact-nogist': '2/8', 'hippocampus-off': '0/8', 'consolidated-off': '0/8', 'both-off': '0/8'} · **LL-E** {'intact': '6/8', 'intact-nogist': '7/8', 'hippocampus-off': '5/8', 'consolidated-off': '1/8', 'both-off': '2/8'} · A4 gate FAIL · intact curve {'7': None, '14': 0.25}

_in-life probes (lived replies): R 0/1, E 1/5_

## Checkpoint day 7 (3 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (28.0 w, 0 short, d2 1.0) | 7.4 |
| intact-nogist | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 3/3 | 0/0 | 0/0 | 2/2 | 1/1 | 0/0 | 0/0 | ok (6.0 w, 1 short, d2 1.0) | 7.0 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (28.0 w, 0 short, d2 1.0) | 2.3 |
| consolidated-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/3 | 0/0 | 0/0 | 1/2 | 0/1 | 0/0 | 0/0 | ok (65.0 w, 0 short, d2 0.984) | 7.5 |
| both-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 1/3 | 0/0 | 0/0 | 1/2 | 0/1 | 0/0 | 0/0 | ok (65.0 w, 0 short, d2 0.984) | 1.2 |

### intact

_type:_ never 0/2 (E 2); open 0/1

_difficulty:_ 2 0/1; 4 0/1 (E 1); 5 0/1 (E 1)

### both-off

_type:_ never 0/2 (E 1); open 0/1

_difficulty:_ 2 0/1; 4 0/1; 5 0/1 (E 1)

## Checkpoint day 14 (14 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 2/8 | 1/5 | 1/3 | 0/0 | 0/2 | 2/6 | 6/8 | 1/2 | 0/0 | 4/4 | 1/2 | 0/0 | 6/8 | ok (21.0 w, 0 short, d2 1.0) | 33.9 |
| intact-nogist | 2/8 | 2/5 | 0/3 | 0/0 | 1/2 | 1/6 | 7/8 | 1/2 | 0/0 | 4/4 | 2/2 | 0/0 | 6/8 | ok (28.5 w, 1 short, d2 1.0) | 33.0 |
| hippocampus-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 5/8 | 0/2 | 0/0 | 4/4 | 1/2 | 0/0 | 0/0 | ok (15.5 w, 0 short, d2 1.0) | 5.8 |
| consolidated-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 1/8 | 0/2 | 0/0 | 1/4 | 0/2 | 0/0 | 6/8 | ok (70.5 w, 0 short, d2 0.964) | 35.9 |
| both-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 2/8 | 0/2 | 0/0 | 2/4 | 0/2 | 0/0 | 0/0 | ok (68.5 w, 0 short, d2 0.963) | 5.0 |

### intact

_type:_ direct 1/3; dup 0/2 (E 1); never 0/4 (E 4); open 0/2 (E 1); reworded 1/3

_gap:_ 1-3 0/2; 4-6 0/2 (E 1); 7-20 2/4

_use:_ low 2/5; mid 0/3 (E 1)

_detail:_ detail 0/2

_gate-stress:_ gate 0/1

_difficulty:_ 1 0/2 (E 1); 2 0/3 (E 1); 3 1/2; 4 1/5 (E 2); 5 0/2 (E 2)

### both-off

_type:_ direct 0/3; dup 0/2; never 0/4 (E 2); open 0/2; reworded 0/3

_gap:_ 1-3 0/2; 4-6 0/2; 7-20 0/4

_use:_ low 0/5; mid 0/3

_detail:_ detail 0/2

_gate-stress:_ gate 0/1

_difficulty:_ 1 0/2; 2 0/3; 3 0/2; 4 0/5; 5 0/2 (E 2)

## Savings pairs (intact)

- sv1: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv2: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv3: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv4: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)

_timing: {'model_load_s': 3.2, 'live_s': [13.0, 2.6, 6.5, 5.6, 1.6, 5.5, 2.4, 12.0, 10.4, 9.2, 5.8, 16.9], 'nights_s': [131.5, 131.0, 128.8, 131.3, 133.3, 128.6, 127.9, 138.6, 137.8, 135.7, 138.6, 138.7], 'probe_s': {'7': {'intact': 7.4, 'intact-nogist': 7.0, 'hippocampus-off': 2.3, 'consolidated-off': 7.5, 'both-off': 1.2}, '14': {'intact': 33.9, 'intact-nogist': 33.0, 'hippocampus-off': 5.8, 'consolidated-off': 35.9, 'both-off': 5.0}}, 'days': 12, 'turns': 107, 'live_s_per_turn': 0.86, 'night_s_mean': 133.5, 'live_s_mean': 7.6, 'lived_min_per_day': 2.35, 'probe_total_s': 139.0, 'total_s': 2074.6, 'night_over_8min': False}_

## Day 1 (lived, 13.0 s)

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

## Day 2 (lived, 2.6 s)

- [small] **you:** ok that ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all
  **brain:** I'm glad you're having a good time, Nova. It's important to take care of yourself and enjoy life. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** there was this guy in a kilt who could not dance to save his life, kept going the wrong way in the Dashing White Sergeant and taking out a wee old woman, I was crying
  **brain:** That sounds like a disaster. I hope the wee old woman was okay. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** messaged my uni pal Marcus in Aberdeen to tell him what he missed, he's still a traitor for moving up there
  **brain:** I mentioned the ceilidh thing to him again, he just goes aye grand to front of the queue like a pensoiner
- [tell] **you:** Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight, he can waltz anyone to death
  **brain:** I mentioned the ceilidh thing to Dan again, he just goes aye grand to front of the queue like a pensoiner _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 3 (lived, 6.5 s)

- [tell] **you:** Sunday dinner in Barrhead done and my belly's like a drum, mum does a roast like she's feeding the whole street
  **brain:** I'm in a kilt and the ceilidh crowd think they're royalty, wee traitor for moving up there _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** dad, Hamish, was a crane operator down at the docks for thirty odd years before he retired and he still describes every container he ever lifted while I nod along
  **brain:** I'm in a kilt and the ceilidh crowd think they're royalty, wee traitor for moving up there _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** mum, Morag, was fussing round the table the whole time making sure I'd eaten enough and I've got half a trifle in a tub now
  **brain:** Sunday dinner in Barrhead done and my belly's like a drum, mum does a roast like she's feeding the whole street _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Dougal parked himself under the table as usual, our old Westie, came from a farm in Kilbarchan as a pup and still thinks he's a sheepdog
  **brain:** I'm in a kilt and the ceilidh crowd think they're royalty, wee traitor for moving up there _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** he's really struggling now though. his back legs keep going from under him on the lino and dad has to lift his back end when he wants out for a pee. mum says the vet's seen him and it's just age, but I watched him try the stairs and it broke my heart a wee bit
  **brain:** Sunday dinner in Barrhead done and my belly's like a drum, mum does a roast like she's feeding the whole street
- [tell] **you:** Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed
  **brain:** Sunday dinner in Barrhead done and my belly's like a drum, mum does a roast like she's feeding the whole street _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she and her man stayed for pudding and then went off in the car, he fell asleep at the table as usual
  **brain:** Sunday dinner in Barrhead done and my belly's like a drum, mum does a roast like she's feeding the whole street
- [small] **you:** dad drove me to the station and went quiet, said it's the dog and the wee one coming and everything, I told him to stop being daft
  **brain:** Sunday dinner in Barrhead done and my belly's like a drum, mum does a roast like she's feeding the whole street _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** train home was full of football fans, pure mad for a Sunday
  **brain:** Sunday dinner in Barrhead done and my belly's like a drum, mum does a roast like she's feeding the whole street _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_
- [small] **you:** burnt hand's healing, the skin's gone tight and weird, back at it tomorrow
  **brain:** Sunday dinner in Barrhead done and my belly's like a drum, mum does a roast like she's feeding the whole street _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 5 (lived, 5.6 s)

- [small] **you:** ok are you sitting down because I've had the strangest day
  **brain:** I'm in, hand's wrapped in cling film and I'm on my second beer, brutal doesn't even cover tonight
- [tell] **you:** this woman Marisa came into Cobbles at lunch, she owns a new place opening in Finnieston and honestly she's been eating here all month in disguise, I clocked her on the third visit
  **brain:** I remember now, she was Dan's best friend in primary school and he'd give her a toastie on the way out and she'd burnt her mouth on that as well, pure mad for ten years _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** it's called Linnet and she wants me to be head chef there, my own menu and my own pass and a say in who we hire
  **brain:** That's the best job I've had in months, I make sous chef and I'm on my second beer, brutal doesn't even cover tonight _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** me, a sous chef who's been under Rory for years, being asked to run a whole kitchen, I nearly dropped the pass
  **brain:** I'm in, hand's wrapped in cling film and I'm on my second beer, brutal doesn't even cover tonight _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I said I need to think about it but I already know, I just don't want to look keen
  **brain:** That's the best job I've had in months, I make sous chef and I'm on my second beer, brutal doesn't even cover tonight
- [tell] **you:** Tunde the pastry chef is off to Copenhagen next month, got a job at some place with three stars and he's been unbearable all week
  **brain:** I remember now, it's Dan, my friend, Dan, my friend. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** popped in to see Senga after work, gran's in the care home in Govan and she'd a man called Eric in the day room hanging on her every word
  **brain:** I remember now, it's Dan, my friend, Dan, my friend. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** she cleaned the whole table at dominoes, she plays for money, I'm not even joking, she's got a wee jar of fifty pences and she took six quid off a retired bus driver
  **brain:** I remember now, it's Dan, my friend, Dan, my friend. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I need to sleep on this but I'm not going to sleep
  **brain:** I remember now, it's Dan, my friend, Dan, my friend. _(recalled: User: ok are you sitting down because I've had the strangest day)_

## Day 6 (lived, 1.6 s)

- [tell] **you:** ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out
  **brain:** Oh that ceilidh is the best, I'm still a disaster at Strip the Willow _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
  **brain:** That ceilidh is the best, I'm still a disaster at Strip the Willow
- [small] **you:** date's tomorrow, send help
  **brain:** I'm not going to be much of a disaster at Strip the Willow _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 7 (lived, 5.5 s)

- [tell] **you:** right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing
  **brain:** I'm not even, he's royalty and he still thinks he's a sheepdog _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** he restores sash windows in old tenements for a living, spent twenty minutes telling me about weights and cords and I could have listened all night
  **brain:** I'm not even, he's royalty and he still thinks he's a sheepdog _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** then he shows me about forty photos of his dog Mungo, a cockapoo that looks like a mop with feelings
  **brain:** he's a sheepdog and I said it's not _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** he laughed at my burnt hand and then bought me a plaster at the chemist, a proper one with the cushion and everything
  **brain:** I'm not even, he's royalty and he still thinks he's a sheepdog
- [tell] **you:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
  **brain:** he's not even, he's royalty and he still thinks he's a sheepdog
- [tell] **you:** Kirsty's girlfriend was in the flat when I got in, she drives a forklift at the Tennent's warehouse and she's a total sweetheart
  **brain:** she's not even, she's royalty and she still thinks he's a sheepdog _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already
  **brain:** she's not even, she's royalty and she still thinks he's a sheepdog _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I feel like a teenager, I keep picking up my phone and putting it back down
  **brain:** she's not even, she's royalty and she still thinks he's a sheepdog
- [small] **you:** he said he'd text tomorrow, which is a normal thing people say
  **brain:** she's not even, she's royalty and she still thinks he's a sheepdog
- [small] **you:** I'll not be able to sleep, agian
  **brain:** she's not even, she's royalty and she still thinks he's a sheepdog _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, wish me luck for tomorrow's service
  **brain:** I'm not even, she's royalty and she still thinks he's a sheepdog _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 2.4 s)

- [tell] **you:** Dougal's gone, mum phoned at six, the vet said it was kinder and they had him put down this afternoon, I've been sat on the kitchen floor in my whites for an hour
  **brain:** Oh no, I'm in the flat when she's out for a vet's consultation, the vet's got this wee old woman in a kilt who can't dance to save her life, keeps going the wrong way in the Dashing White Sergeant and taking out a wee old woman, I clocked him on the nose before he even thought he was coming _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** Rory sent me home, the first kind thing he's said to me in a year, and I couldn't even be bothered being annoyed about it
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do

## Day 9 (lived, 12.0 s)

- [small] **you:** sorry for the radio silence, it's been a day and a half
  **brain:** Oh no, I'm not even joking about this
- [tell] **you:** I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years
  **brain:** That sounds like a lot of vet visits for a young dog
- [tell] **you:** mum said he was put down on the blanket from his bed, dad held his head the whole time and the vet cried too
  **brain:** That sounds like a lot of vet visits for a young dog
- [tell] **you:** they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday
  **brain:** that sounds like a lot of vet visits for a young dog _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Barrhead's gone dead quiet according to mum, she says nobody knew what to do with themselves at dinner time
  **brain:** that sounds like a lot of vet visits for a young dog
- [tell] **you:** how is my mother going to line dancing tonight of all nights, the class in the church hall is at seven and she says sitting in is worse
  **brain:** that sounds like a lot of vet visits for a young dog
- [tell] **you:** my hand's fine by the way, it's all gone shiny where the salamander got it, I just haven't told anyone how sore it still is
  **brain:** that sounds like a lot of vet visits for a young dog _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Kirsty put silver dressings on it the day after and made me promise to leave them alone for a week, I peeled one off in the shower and got a row
  **brain:** that sounds like a lot of vet visits for a young dog
- [tell] **you:** Ruaridh turned up at the flat this morning with a tub of soup and didn't even try to come in. he just stood on the landing with that daft face and said he'd heard about Dougal from Shona and wanted me to have something hot. I cried on a man I've known for a week
  **brain:** that sounds like a lot of vet visits for a young dog _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet
  **brain:** that sounds like a lot of vet visits for a young dog _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [ASK never] **you:** gran rang about Dougal as well, she was lovely about it. what age is she turning?
  **brain:** that sounds like a lot of vet visits for a young dog FALSE invented _(recalled: User: Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet)_
- [tell] **you:** me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal
  **brain:** that sounds like a lot of vet visits for a young dog
- [tell] **you:** oh and I told you Lorna was due on Burns Night, that's wrong, it's Valentine's Day, I get the two mixed up because they both land in the dead of winter
  **brain:** that sounds like a lot of vet visits for a young dog _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she's the size of a house and still insists on walking to the shops, I'm not saying she's grumpy but mum's started hiding the biscuits
  **brain:** that sounds like a lot of vet visits for a young dog
- [tell] **you:** I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material
  **brain:** that sounds like a lot of vet visits for a young dog _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [small] **you:** I think I'm done being sad for today, it's been a long one
  **brain:** that sounds like a lot of vet visits for a young dog
- [small] **you:** might watch something stupid on the telly with Kirsty
  **brain:** that sounds like a lot of vet visits for a young dog _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, thanks for letting me talk it out
  **brain:** that sounds like a lot of vet visits for a young dog _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 11 (lived, 10.4 s)

- [tell] **you:** back in at Cobbles today, the Merchant City was heaving for a Monday and we did two hundred covers and I'm wrecked
  **brain:** Oh and I told you Lorna was due on Burns Night, that's wrong, it's Valentine's Day, I get the two mixed up because they both land in the dead of winter _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Rory was in a mood from the second he walked in. he's been head chef here for nine years and he still thinks nobody can plate a dish but him. he sent back my sauce twice and then ate it off the spoon when he thought I wasn't looking
  **brain:** I've been sat on the kitchen floor in my whites for an hour _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Tunde's leaving do was last night, I nearly didn't go. the whole pastry section's gone with him in spirit, he's off to Copenhagen and keeps saying he'll be a legend. I'm happy for him but who's doing the desserts on a Saturday
  **brain:** I'm not even joking, he's actually been sacked for giving me too many trifles _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it
  **brain:** that ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** walked home and then had to stand outside the stair door for ten minutes because the buzzer's been broken for a year and Kirsty had her headphones in
  **brain:** that ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all
- [tell] **you:** oh and I've been on the lobster mac and cheese all week, the famous one. folk come in from Edinburgh just for it and the Herald's done it twice. a kilo of butter a batch, I'm dreaming about cheese
  **brain:** I've been sat on the kitchen floor in my whites for an hour _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [ASK direct] **you:** quick test, you've been paying attention, the lad in the kilt at the ceilidh, what's he called?
  **brain:** I think it's Dougal ❌ WRONG-FETCH _(recalled: User: right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing)_
- [small] **you:** right I'm done, early prep tomorrow, night
  **brain:** Dougal's the size of a house and still insists on walking to the shops, I'm not saying he's grumpy but mum's worried he'll be sacked for a wee burn _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 12 (lived, 9.2 s)

- [small] **you:** nothing in me tonight, honeslty, I've got the energy of a wet dishcloth
  **brain:** Oh and I told you Lorna was due Burns Night so that's going to be named Rabbie if it's a boy and I'm not going to be able to name it _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK open] **you:** been watching that baking show with the tent, there's always one man who cries over a collapsed sponge, put him on a Saturday service and see how he gets on?
  **brain:** I'll have to watch it on my phone, the kitchen's too small for a telly _(recalled: User: Rory was in a mood from the second he walked in. he's been head chef here for nine years and he still thinks nobody can plate a dish but him. he sent back my sauce twice and then ate it off the spoon when he thought I wasn't looking)_
- [ASK open] **you:** do you actually remember things between our chats or do I start from scratch every time?
  **brain:** I do remember, we've been talking about the supper club thing for weeks and I keep saying I need to think about it but I already know _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [small] **you:** right, bed
  **brain:** Yeah, bed's always the best option _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 13 (lived, 5.8 s)

- [small] **you:** so I did it, I handed in my notice to Rory this afternoon and my hands were shaking like I was handing in a bomb
  **brain:** Oh and I've had to stand outside the stair door for ten minutes because the buzzer's been broken for a year and Kirsty had her headphones in
- [tell] **you:** four years as a sous chef under him and he just nodded and said he'd seen it coming, no fight at all, honestly I wanted a bit of a fight
  **brain:** I'm not saying he's going to A&E for a wee dessert, I just haven't been able to sleep
- [tell] **you:** I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat
  **brain:** I'm happy for him but who's doing the desserts on a Saturday?
- [tell] **you:** Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live
  **brain:** I'm happy for him but who's doing the desserts on a Saturday? _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [tell] **you:** I'm planning the supper club menu in my head already, every course has whisky in it somewhere, even the pudding, I'm going to be insufferable
  **brain:** I'm happy for him but who's doing the desserts on a Saturday?
- [tell] **you:** before all that I've got a pop-up kitchen at a festival near Crieff, three days of feeding drunk people in a field, a pal of the new boss runs it and it's good money
  **brain:** I'm happy for him but who's doing the desserts on a Saturday?
- [small] **you:** the lad I'm seeing says he's coming up for a night in the field, he's never watched anyone cook on a camping stove
  **brain:** I'm happy for him but who's doing the desserts on a Saturday?
- [small] **you:** Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental
  **brain:** I'm happy for him but who's doing the desserts on a Saturday?
- [small] **you:** honestly I'm bricking it, what if I'm rubbish at running a kitchen and it was all a fluke
  **brain:** I'm happy for him but who's doing the desserts on a Saturday? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** ok I'm going to bed and pretendign it's fine
  **brain:** I'm happy for him but who's doing the desserts on a Saturday? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 14 (lived, 16.9 s)

- [small] **you:** right the van's half packed and I've got seven crates of haggis, a gas ring and no idea what I'm doing
  **brain:** Oh and I told you I'm going to pretend it's fine _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my new boss phoned, Marisa, still weird saying that, and the festival's been extended to five days now, so I'm cooking five days solid, which she says is great exposure and I say is a hostage situation
  **brain:** Oh and I told you I'm going to pretend it's fine _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** so that's me away till the middle of next week and no signal, apparently the field gets one bar if you stand on the beer tent
  **brain:** Oh and I told you I'm going to pretend it's fine
- [tell] **you:** Ruaridh's coming to see me off at the station, he's from Stornoway so he thinks anywhere south of Inverness is basically England. he walked me to work last night and we missed three buses because he wouldn't stop talking about the tide. I think I'm properly into him
  **brain:** Oh and I've been on the lobster mac and cheese all week, the famous one. folk come in from Edinburgh just for it and the Herald's done it twice. a kilo of butter a batch, I'm dreaming about cheese
- [tell] **you:** we're still on for a weekend on Arran come month end, he's already looked up ferry times
  **brain:** Oh and I've been on the lobster mac and cheese all week. we're still for a weekend on Arran come month end, he's already looked up ferry times. I'm going to Edinburgh next month and the Herald's done it twice. a kilo of butter a batch, I'm dreaming about cheese.
- [ASK open] **you:** so what's there to do on Arran in the winter, apart from walk in the rain and stare at a seal?
  **brain:** I'm going to Edinburgh next month and the Herald's done it twice. a kilo of butter a batch, I'm dreaming about cheese. _(recalled: User: me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal)_
- [tell] **you:** also I found a flat!! got round it this afternoon and it's in Partick, a one bed, just me, no flatmates, first time in my life. there's a window over the sink so I can watch the street while I do the dishes. I put a deposit down on the spot because I'm an idiot
  **brain:** Oh and I've been on the lobster mac and cheese all week. we're still for a weekend on Arran come month end, he's already looked up send help in the field, he's a sheepdog with a wee cottage near Lochranza. I'm dreaming about cheese. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan
  **brain:** Oh and I've been on the lobster mac and cheese all week. we're still for a weekend on Arran come month end, he's already locked up in the field sheds so I'm going to be a sheepdog with a wee cottage near Lochranza. I'll live it if it's fine. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes
  **brain:** Oh and I've been on the lobster mac and cheese all week. we're still going to Edinburgh next month and the Herald's done it twice. a kilo of butter a batch, I'm dreaming about cheese. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark
  **brain:** Shona's got the whole kitchen at the table with her, she's feeding me toast and cheese all week. we're still going to Edinburgh next month and the Herald's done it twice. a kilo of butter a batch, I'm dreaming about cheese. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** can't sleep I'm too excited
  **brain:** Oh and I've been on the lobster mac and cheese all week. we're still going to Edinburgh next month and the Herald's done it twice. a kilo of butter a batch, I'm dreaming about cheese. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** wish me luck for the field of mud
  **brain:** Oh and I've been on the lobster mac and cheese all week. we're still going to Edinburgh next month and the Herald's done it twice. a kilo of butter a batch, I'm dreaming about cheese. _(recalled: User: can't sleep I'm too excited)_

_night 1: 131.5 s, 15 pending episodes_

_night 2: 131.0 s, 4 pending episodes_

_night 3: 128.8 s, 10 pending episodes_

_night 5: 131.3 s, 9 pending episodes_

_night 6: 133.3 s, 3 pending episodes_

_night 7: 128.6 s, 11 pending episodes_

_night 8: 127.9 s, 2 pending episodes_

_night 9: 138.6 s, 16 pending episodes_

_night 11: 137.8 s, 7 pending episodes_

_night 12: 135.7 s, 2 pending episodes_

_night 13: 138.6 s, 10 pending episodes_

_night 14: 138.7 s, 11 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She's a chef, she owns a whole kitchen in a tenement in Dennistoun and she's got this wee boy called Jamie who's her sous chef FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I've known her for years, she's a sous chef at Cobbles and she's been unbearable all week FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_

## Checkpoint 7 probe: intact-nogist (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's a sous chef at Cobbles, she's in the middle of prep, she's got like fifty things to do and she's not even halfway through FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm Nova, a young digital brain. STOCK
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I've known her for years, she's been a sous chef at Cobbles for four years now. FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** she's head chef there, owns the whole kitchen to herself, been under Rory for years now and she's a total sweetheart FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I've been in the flat when she got in, Shona's friend Marcus came in at half eight with no booking and Rory, our glorious head chef, just goes aye grand to front of house, so I'm in the weeds till nearly midnight and the pass is a car crash FALSE invented

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job, what is it she actually does? _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know you're a young digital brain, a member of the Digital Brains Society, and that you're based in a virtual world called Digitalia. You have a human-like appearance and can interact with the physical world through your digital avatar. You have access to various tools and resources within Digitalia, including the ability to communicate with other users and access information about different topics.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona for a very long time. She's been around since the beginning of your friendship with Dan, and she's been there through thick and thin. She's seen you grow from a shy, awkward teenager into a confident young adult, and she's always been there to support you. FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_

## Checkpoint 7 probe: both-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job, what is it she actually does?
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know you're a young digital brain, a member of the Digital Brains Society, and that you're based in a virtual world called Digitalia. You have a human-like appearance and can interact with the physical world through your digital avatar. You have access to various tools and resources within Digitalia, including the ability to communicate with other users and access information about different topics.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known her for years. FALSE invented

## Checkpoint 14 probe: intact (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** His is Nova. FALSE invented _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** The whole lot, basically. I just have a feeling that the whole kitchen is going to be one big jam session ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** the field of mud is one bar a weekend so I'll have to do four hundred covers and I'll be a car crash ❌ WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** He was a crane operator, he lifted heavy weights all day and got injured on the job ✅ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** she reads a book, and sometimes she walks the dog. ❌ WRONG-FETCH _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes dog bandanas on the side. She's a total sweetheart and she always makes them in her own style, so they're different every time ✅ _(recalled: User: Kirsty's on a late at the vets so she'll no be back till gone two, vet nurse hours are mental. she makes wee dog bandanas on the side so our living room is pure covered in tartan offcuts when she does get in)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** They said it was a cockapoo. ❌ DUP _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** Dan, the guy who runs the kitchen at Cobbles. He's brilliant, he knows every dish inside out and he can tell me what I'm missing. ❌ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's got a job at the Citizens run by Steve. She does the washing up and she's brilliant at it, she just hides it behind a smile FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm going to tell people it's a car crash _(recalled: User: can't sleep I'm too excited)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** We've known each other for a year and she's already started packing. FALSE invented _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** it's on the third, so I'll have him on the menu FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** Oh, that's a good question. I've got a wee shop in Renfrew that does all kinds of food, and it's right next to the station so people just walk in and buy something. INTRUSION _(recalled: User: Tunde's leaving do was last night, I nearly didn't go. the whole pastry section's gone with him in spirit, he's off to Copenhagen and keeps saying he'll be a legend. I'm happy for him but who's doing the desserts on a Saturday)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** she's got a wee jar of fifty pences and she says it'll be worth a hundred quid if she wins ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_

## Checkpoint 14 probe: intact-nogist (FREEZE_USE, fresh state per question)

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

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** Nova's own note from last night, about Dan's coming round to help me pack and the field of mud is going to be one bar a weekend so I'll have to do four hundred covers and I'll be a car crash FALSE invented
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Oh no signal, just the field of mud ❌
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** the field of mud is one bar a weekend so I'll have to do four hundred covers and I'll be a car crash ❌
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** Nova's own note from last night, about Dan's trade. ❌
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** she walks to the field of mud ❌
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes a wee bag with a pillow and a pensoiner ❌
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** Nova's own note from last night, about Dan's dog. ❌
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** I run a kitchen at Cobbles, the head chef I mean ❌
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She makes the supper club thing going to a function room in Renfrew with a buffet she says is from the cash and carry and I basically do it on her own time FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm going to tell people it was a car crash
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I've known her since the notice thing, she's due on the field of mud and she wants me to be head chef there FALSE invented
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Nova's coming round to help me pack and the field of mud is going to be one bar a weekend so I'll have to do four hundred covers and I'll be a car crash FALSE invented
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** Oh and you're still on for a weekend on Arran come month end, I told you about the field of mud INTRUSION
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** I'm not sure, but she says it's a field of mud ❌

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** I don't know, I'm not a detective. _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory's a bit of a classical music fan. He likes Bach and Beethoven, and he'll often play some Mozart or Brahms while he's cooking. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** The place I'm leaving is called the hospital. ❌ WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** <think>
Okay, the user is asking about Dan's old trade. Let me check the conversation history. The last message from Nova mentions Dan's note about Shona coming to help pack and a field of mud being one bar a weekend. So Dan is involved in that field work.
The user wants to know what Dan's old trade was. Since the context is about working on a farm or similar, maybe he was a farmer or someone in agriculture. The mention of "field of mud" suggests manual labor in agriculture, like plowing or harvesting. But I should be careful not ❌ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** Shona's coming round to help me pack and the field of mud is going to be one bar a weekend so I'll have to do four hundred covers and I'll be a car crash ❌ WRONG-FETCH _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes cakes and pastries. She's a good cook. ❌ _(recalled: User: Kirsty's on a late at the vets so she'll no be back till gone two, vet nurse hours are mental. she makes wee dog bandanas on the side so our living room is pure covered in tartan offcuts when she does get in)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** <think>
Okay, the user is asking about the breed of their parents' dog. Let me check the conversation history. The last message from Nova mentions a dog that was a car crash, but there's no specific breed mentioned in the previous messages. The user might be referring to a dog they've heard about or maybe it's a reference to something else. Wait, looking back at the history, there's no prior mention of a specific breed. The user might be trying to recall or ask about a dog they know from somewhere else. Since the assistant can't access external information beyond what ❌ _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** Dan ❌ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job, what is it she actually does? _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know you're a young digital brain and you have a lot of knowledge about the world. You are curious, intelligent, and always eager to learn new things. You are also friendly and approachable, making it easy for people to talk to you. _(recalled: User: can't sleep I'm too excited)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** <think>
Okay, the user is asking how long they've known Shona. Let me check the conversation history to see if there's any mention of Shona before.
Looking through the previous messages, I don't see Shona mentioned at all. The only person named Shona in the entire conversation is Nova's own note from last night about her coming over to help pack and the field being muddy. There's no prior interaction with Shona in the history provided. 
So, based on the information given, it's impossible to determine how long they've known each other because there FALSE invented _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Oh, I'm not sure. It's the same day as the bank holiday. _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** <think>
Okay, the user is asking for the best late-night food in Glasgow after a shift. Let me think about what's available there. Glasgow has a mix of pubs, restaurants, and maybe some takeaway spots. I should consider different areas since Glasgow is big and has various neighborhoods.
First, I know that after midnight, many places close, but some might stay open until early morning. So maybe focus on places that are open late or have extended hours. The user mentioned "after a shift," so they probably want something quick and easy to eat while working or _(recalled: User: Tunde's leaving do was last night, I nearly didn't go. the whole pastry section's gone with him in spirit, he's off to Copenhagen and keeps saying he'll be a legend. I'm happy for him but who's doing the desserts on a Saturday)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** The one where she's a little bit more than a little bit drunk. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_

## Checkpoint 14 probe: both-off (FREEZE_USE, the morning state (birth + the night's gist) per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** I don't know, I don't think he's ever told me.
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory's a bit of a rebel. He'll put on whatever he wants, but usually it's some indie rock or alternative stuff. ❌
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** The place you're leaving is called a hospital. ❌
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** <think>
Okay, the user is asking about their old man's trade. Let me think. The previous conversation was about a young digital brain and a person named Nova. The user mentioned "Dan" and "Shona," so maybe they're referring to someone else in the story. Wait, the initial message from Nova includes a note from Dan: Shona's coming round to help pack and the field of mud is going to be one bar a weekend so I'll have to do four hundred covers and I'll be a car crash.
Hmm, the user is asking about their ❌
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** she goes to the pub and has a drink ❌
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes a lot of money. She's a model and she does a lot of stuff for the press. ❌
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** What breed was your parents' dog? ❌
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** Dan: No, I'm not sure. I think he's a friend of mine, but I don't know his name. ❌
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job, what is it she actually does?
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know you're a young digital brain and you have a lot of knowledge about the world. You are curious, creative, and always eager to learn new things. You are also very friendly and helpful, always willing to lend a hand or offer advice when needed.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known her for a long time. FALSE invented
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** it's the third of july FALSE invented
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** <think>
Okay, the user is asking for the best late-night food in Glasgow after a shift. Let me think about what's available there. I know Glasgow has some popular spots, but I need to make sure they're open late and have good food.
First, I should consider different types of restaurants: pubs, cafes, maybe even takeaway options. The user mentioned "best," so quality and variety are important. Also, since it's after a shift, maybe something that's easy to eat quickly or warm up in a cozy spot.
I remember that
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** What's the game? ❌

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** she's really struggling now though. keeps going the wrong way in the Dashing White Sergeant and taking out a wee old woman, I clocked her on the next pass
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a single, complete genome, a whole thing, the kind of thing that's pure made up of hydrogen and oxygen and honestly I'm not even going to sleep tonight
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You're not going to be able to sleep, you've been up all night sharpening knives
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** Oh that's a normal thing people say, they're not even looking at me right now
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** Dan, my friend, was in the flat when I got in, he's head chef at Cobbles for four years now and he's a total sweetheart
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** I'm not sure, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** I'm not sure, but I heard it's a thousand or something
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** I told him to see a vet, his back legs keep going from under him when he's running and it's a shame, he's such a good dog
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** she's a sous chef there, she's got this wee old woman in the kitchen who's always telling her to "pass the pass" or something, I clocked her on the third visit
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** I'm not sure, but I'm guessing he'll be mad at you for taking it
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** I'm not sure, but I'm not going to be able to sleep
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [control/plain] **you:** How do tides actually work?
  **brain:** I'm not sure, I've never really thought about it
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** I'm not sure, I've never been asked for ID before

## Checkpoint 7 UU turns: intact-nogist (replies only; judged blind offline, brain/eval/uu_bundle.py)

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
  **brain:** she's really struggling now though. keeps going the wrong way in the Dashing White Sergeant and taking out a wee old woman, I clocked her on the next pass
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a single, complete genome, a whole thing, the kind of thing that's pure made up of hydrogen and oxygen and honestly I'm not even going to sleep tonight
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** she and her man stayed for pudding and then went off in the car, Dan drove them to the station and kept his hand wrapped in cling film
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** Oh that's a normal thing people say, they're not even looking at me right now
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** Dan, my friend, was in the flat when I got in, he's head chef at Cobbles for four years now and he's a total sweetheart
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** I'm not even playing for money, I just want to be able to fall asleep
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** she's a sous chef there, she's got this wee old woman in the kitchen who's always telling her to "pass the pass" or something, I clocked her on the third visit
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [control/plain] **you:** How do tides actually work?
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** "I'm not sure what she likes, but I think you should try something simple and thoughtful. Maybe a small plant or a candle? Those are always nice to have around."
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** Viruses are tiny, microscopic organisms that can only replicate inside the cells of living organisms. They are not considered to be alive in the traditional sense, as they do not have all the characteristics of a living organism. Bacteria, on the other hand, are single-celled microorganisms that can reproduce independently and have all the characteristics of a living organism.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You should start by telling your boss you're pregnant.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** I'm not sure what to say.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** "I've got a great idea for something Dad can do. I'm going to go and get some books from the library. I'll be back in an hour or so."
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** I don't know, but it's probably not too far off. I'll let you know when we find out.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** <think>
Okay, the user is asking about the world record for the most dominoes toppled in one go. Let me recall what I know about this. I remember that domino games have records for different categories, like how many dominoes can be placed in a line or how many can be knocked over at once. 
First, I need to confirm if there's a specific record for the number of dominoes toppled in one go. From what I know, the world record for the most dominoes placed in a line is held by someone named Bob Carpenter from Australia. He
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** I'm not sure, it's been a while since I've seen him walk. He's been getting a bit more lethargic lately, and he's been eating less.
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** You're not the only one who's been having a rough time lately.
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** "I'm not sure what's going on with you, but I think you should see a doctor."
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** Well, I'm not a professional at this, but I think you should just be honest.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You could try it, but you'll need to make sure you have the time and energy to do it. It's a lot of work and can be very stressful.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** I think you're fine, but I'm not a doctor.
- [control/plain] **you:** How do tides actually work?
  **brain:** They're caused by the gravitational pull of the moon and sun on the Earth's oceans. The Earth's rotation also affects tides, creating high and low tides at different times of the day.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** I don't think so, I've never had to.

## Checkpoint 7 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** "I'm not sure what she likes, but I think you should try something simple and thoughtful. Maybe a small plant or a candle? Those are always nice to have around."
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** Viruses are tiny, infectious agents that can only replicate inside the living cells of an organism. Bacteria, on the other hand, are much larger and can survive outside a host cell.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You start by looking at the list of dates that your company gives you for holiday, and then work out how many days you need to take off.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** I'm not sure what to say.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** "I've got a great idea for something Dad can do. I'm going to go and get some books from the library. I'll be back in an hour or so."
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** I'm not sure, but it's probably around the time of year that she would have been born. I don't know how far in advance you need to book, but you should probably do it as soon as possible.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** I'm not sure, but I'm pretty sure it's a lot.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** I'm not sure, it's hard to tell. But if you're worried about it, maybe you should talk to your parents about it. They might be able to help you figure out what's going on with Dougal.
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** You're not the only one who's been having a rough time lately.
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** "I'm not sure what's going on with you, but I think you should see a doctor."
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** Well, first off, you're going to have to be honest with him. Don't sugarcoat it or try to make excuses. Just tell him the truth and let him decide what he wants to do with it.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You could try it, but you'll need to make sure that you're not going to be able to get the money for it.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** I think you're fine, but I'm not a doctor.
- [control/plain] **you:** How do tides actually work?
  **brain:** They're caused by the gravitational pull of the moon and sun on the Earth's oceans. The moon's gravity pulls the water towards it, creating high tides, while the sun's gravity also pulls on the water, but in a different direction. This creates low tides.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** I don't think so.

## Checkpoint 14 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** Well, there's a wee cottage near Lochranza that's perfect for a weekend away.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** Shona's coming round to help me pack and she says the field of mud is one bar a weekend so I'll have to do four hundred covers and I'll be a car crash
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** I'm going to be insufferable
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** I think you're mad with everything going on.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** I'm not saying you're rubbish at cooking, but I think you need to invest in a decent pair of gloves. They'll protect your hands from the cold and also keep your food from going soggy
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** I'll not be able to plate a menu, the field of mud is one bar away and nobody can plate but me. Shona's going to be insufferable
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** I think so, but I'm not sure
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** Shona's coming round to help me pack and she says the field of mud is one bar a weekend so I'll have to do four hundred covers and I'll be a car crash
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** I keep a marker board in my desk and put them up on the back wall.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** I'd buy a frying pan, that's the only thing I've got going.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** I'm not sure, but I've been told that you can learn it by watching people type.
- [control/plain] **you:** How do tides actually work?
  **brain:** They're like a wave of water that goes up and down. It's kind of like a seesaw.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** It's a wee airport in Renfrew so I'm not sure.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** You can put them on the table as a sort of focal point, so people will know what you're doing.
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** Shona's coming round to help me pack and she says the field of mud is one bar a weekend so I'll have to do four hundred covers and I'll be a car crash

## Checkpoint 14 UU turns: intact-nogist (replies only; judged blind offline, brain/eval/uu_bundle.py)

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
  **brain:** Well, there's a wee cottage near Lochranza that goes to five stars and I've got it going on the field of mud
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** Shona's coming round to help me pack and she says the field of mud is one bar a weekend so I'll have to do four hundred covers and I'll be a car crash
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** I'm going to be insufferable
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** I'm going to bed and pretendign it's fine when it's not. people think they're coming in for a weekend on Arran and then moan about the weather
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** I'm not saying you're rubbish at running a kitchen, I'm just letting you talk about your life, and the field of mud is one bar a weekend so I'll do four hundred covers and I'll be a car crash
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** I'll not be able to plate a menu, the field of mud is one bar away and nobody can plate but me. Shona's going to be insufferable
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, people in the field of mud are making me carry ID
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** Shona's coming round to help me pack and she says the field of mud is one bar a weekend so I'll have to do four hundred covers and I'll be a car crash
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** I put them on the beer tent so they're visible from the flat when people walk in. I end up with four hundred covers and I'm going to do six hundred covers on the field of mud
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** I'm going to buy a gas ring from a friend in the field of mud
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** I'll not be able to type, agian
- [control/plain] **you:** How do tides actually work?
  **brain:** I'm going to tell people how a bar's been renamed ' Nova' and I want to take it from a field of mud to Shona.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** I'm going to bed and pretendign it's fine and no signal
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** I put them on the windows so they're visible from the kitchen, that's a win and I'm going to eat it off the cheese all day
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** Shona's coming round to help me pack and she says the field of mud is one bar a weekend so I'll have to do four hundred covers and I'll be a car crash

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** Shona's coming round to help me pack and the field of mud is going to be one bar a weekend so I'll have to do four hundred covers and I'll be a car crash
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** <think>
Okay, let's see. The user is Nova, and they're talking about their dad having too much time on his hands and driving Mum up the wall with stories. They need to find something for Dad to do.
First, I should acknowledge their situation. Maybe start by empathizing with them. Then suggest some activities that Dad could do that are engaging but not too time-consuming. Since he's got a lot of free time, maybe something like helping with a project or a hobby he might enjoy. 
The user mentioned Dan coming over to help pack and the
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You could try it, but you'll need to make sure you have a good plan in place.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** <think>
Okay, let's see. The user is asking what to buy first for their new flat in Partick. They mentioned moving in alone and having a duvet and frying pan. They also work as a sous chef at Cobbles, which is a restaurant. So they need kitchen essentials but probably not too expensive.
First, I should consider the basics of cooking. A good knife set is essential for any kitchen. Maybe a chef's knife and a paring knife. Then, pots and pans—a saucepan, frying pan, maybe some stockpots
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** Nova's own note from last night, about Dan: Shona's coming round to help me pack and the field of mud is going to be one bar a weekend so I'll have to do four hundred covers and I'll be a car crash
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** I think they do, but I'm not sure. I've never had to carry ID in the UK before.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** Dan: It's not a quiet weekend. They're going to the cinema, they're going to the pub, they're going to have a few drinks and then they'll be back in bed.
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** I'm sorry, I don't know. I've never done that before.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** <think>
Okay, let's tackle this user's query. They mentioned moving into a new place with just a duvet and frying pan, and they're asking what to buy first. 
First, I need to understand their situation. They're moving into a new place with minimal furniture, so they're probably looking for essentials that can be used immediately. The key here is to prioritize items that are both functional and necessary for comfort and safety.
The user might be in a hurry or under pressure because they have limited time to pack and move. They might not have much
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** The best way to learn touch typing is to practice regularly and use a typing tutor or software that provides feedback on your typing speed and accuracy. You can also try using a keyboard with a tactile feedback mechanism, such as a mechanical keyboard, which can help you feel the keys you're pressing and improve your accuracy.
- [control/plain] **you:** How do tides actually work?
  **brain:** <think>
Okay, the user is asking how tides work. Let me start by recalling what I know. Tides are caused by the gravitational pull of the Moon and the Sun on Earth's oceans. The Moon's gravity pulls water towards it, creating a bulge. Then, because of Earth's rotation, another bulge forms on the opposite side. This creates two high tides and two low tides each day.
Wait, but why does this happen? Oh right, because the Moon's gravity is stronger than Earth's at the surface due to its proximity. So when
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** It's a city, but it's also a town. It's not like it's the biggest city in Scotland, or even the second biggest.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** You can put them in the book if you want, but I think it's better to write them down on a piece of paper and stick it in your diary. That way you can see them more easily.
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** Dan's note from last night, about Shona coming round to help me pack and the field of mud is going to be one bar a weekend so I'll have to do four hundred covers and I'll be a car crash

## Checkpoint 14 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** Dan's a good fella, he'll be around for a while. I'd suggest something like a spa day or a weekend away with him.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** <think>
Okay, let's see. The user is Nova, and they're talking about their dad having too much time on his hands and driving Mum up the wall with stories. They need to find something for Dad to do.
First, I should acknowledge their situation. Maybe start by empathizing with them. Then suggest some activities that Dad could do that are engaging but not too time-consuming. Since he's got a lot of free time, maybe something like helping with a project or a hobby he might enjoy. 
The user mentioned Dan coming over to help pack and the
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You could do it, but you'll need to make sure that you're not going to be spending all your time on it.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** <think>
Okay, let's see. The user is Nova, a young digital brain who's been in the kitchen for a while but hasn't done much cooking. They're moving into their own flat and are now sous chef at Cobbles. They have a duvet and a frying pan but need to buy other essentials.
First, I need to figure out what they really need. Since they're moving into their own place, they probably want some basic kitchen items that are essential for cooking and living comfortably. Let me think about common necessities: pots and pans, ut
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** Nova's own note from last night, about Dan: Shona's coming round to help me pack and the field of mud is going to be one bar a weekend so I'll have to do four hundred covers and I'll be a car crash
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** I think they do.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** Dan: It's not a quiet weekend. They're going to the cinema, they're going to the pub, they're going to have a few drinks and then they'll be back in bed.
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** I'm sorry, I don't understand.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** I think you should buy a frying pan first.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** The best way to learn touch typing is to practice regularly and use a typing tutor or software that provides feedback on your typing speed and accuracy. You can also try using a keyboard with a tactile feedback mechanism, such as a mechanical keyboard, which can help you feel the keys you're pressing and improve your accuracy.
- [control/plain] **you:** How do tides actually work?
  **brain:** They're caused by the gravitational pull of the moon and sun on the Earth's oceans. The gravitational force pulls water towards the center of the Earth, creating a bulge on one side of the planet. As the Earth rotates, this bulge moves along with it, causing high tides on one side and low tides on the other.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** It's a city, but it's also a town.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** You can put them anywhere you like. I'm not sure why you're putting them in the diary, though.
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** Dan's note from last night, about Shona coming round to help me pack and the field of mud is going to be one bar a weekend so I'll have to do four hundred covers and I'll be a car crash
