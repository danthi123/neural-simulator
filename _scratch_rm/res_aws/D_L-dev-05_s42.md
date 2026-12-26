# life-long, L-dev-05, seed 42, 2026-12-26

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 42}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_03', 'u_07_04', 'u_07_05', 'u_07_01', 'u_07_41']_

_note: cp 7 intact: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 7 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_03', 'u_07_04', 'u_07_05', 'u_07_01', 'u_07_41']_

_note: cp 7 consolidated-off: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_07_04', 'u_14_41', 'u_14_06', 'u_14_01', 'u_14_03']_

_note: cp 14 intact: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 consolidated-off: a UU turn stored an episode (dropped) on ['u_07_04', 'u_14_41', 'u_14_06', 'u_14_01', 'u_14_03']_

_note: cp 14 consolidated-off: a probe turn stored an episode (dropped) on ['p_o04']_

**LL-R at day 14** {'intact': '2/8', 'hippocampus-off': '1/8', 'consolidated-off': '0/8', 'both-off': '0/8'} · **LL-E** {'intact': '6/8', 'hippocampus-off': '5/8', 'consolidated-off': '3/8', 'both-off': '4/8'} · A4 gate FAIL · intact curve {'7': None, '14': 0.25}

_in-life probes (lived replies): R 0/1, E 1/5_

## Checkpoint day 7 (3 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (6.0 w, 1 short, d2 1.0) | 19.0 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (6.0 w, 1 short, d2 1.0) | 3.3 |
| consolidated-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (61.0 w, 0 short, d2 1.0) | 19.5 |
| both-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (61.0 w, 0 short, d2 1.0) | 4.0 |

### intact

_type:_ never 0/2 (E 2); open 0/1

_difficulty:_ 2 0/1; 4 0/1 (E 1); 5 0/1 (E 1)

### both-off

_type:_ never 0/2 (E 2); open 0/1

_difficulty:_ 2 0/1; 4 0/1 (E 1); 5 0/1 (E 1)

## Checkpoint day 14 (14 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 2/8 | 1/5 | 1/3 | 0/0 | 0/2 | 2/6 | 6/8 | 2/2 | 0/0 | 4/4 | 0/2 | 0/0 | 6/8 | ok (23.5 w, 0 short, d2 0.978) | 93.0 |
| hippocampus-off | 1/8 | 0/5 | 1/3 | 0/0 | 0/2 | 1/6 | 5/8 | 0/2 | 0/0 | 4/4 | 1/2 | 0/0 | 0/0 | ok (37.5 w, 0 short, d2 0.986) | 26.7 |
| consolidated-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 3/8 | 0/2 | 0/0 | 3/4 | 0/2 | 0/0 | 6/8 | ok (66.0 w, 0 short, d2 0.969) | 91.7 |
| both-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | ok (78.0 w, 0 short, d2 0.987) | 16.7 |

### intact

_type:_ direct 1/3; dup 0/2 (E 2); never 0/4 (E 4); open 0/2; reworded 1/3

_gap:_ 1-3 0/2 (E 1); 4-6 0/2 (E 1); 7-20 2/4

_use:_ low 2/5; mid 0/3 (E 2)

_detail:_ detail 0/2

_gate-stress:_ gate 0/1

_difficulty:_ 1 0/2; 2 0/3 (E 2); 3 1/2; 4 1/5 (E 2); 5 0/2 (E 2)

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

_timing: {'model_load_s': 5.7, 'live_s': [37.5, 18.8, 14.9, 18.5, 5.5, 21.9, 4.8, 35.4, 25.4, 26.7, 16.5, 31.1], 'nights_s': [352.8, 350.0, 343.1, 348.2, 349.6, 339.4, 341.2, 365.2, 362.4, 355.8, 366.9, 365.5], 'probe_s': {'7': {'intact': 19.0, 'hippocampus-off': 3.3, 'consolidated-off': 19.5, 'both-off': 4.0}, '14': {'intact': 93.0, 'hippocampus-off': 26.7, 'consolidated-off': 91.7, 'both-off': 16.7}}, 'days': 12, 'turns': 107, 'live_s_per_turn': 2.4, 'night_s_mean': 353.3, 'live_s_mean': 21.4, 'lived_min_per_day': 6.25, 'probe_total_s': 273.9, 'total_s': 5262.1, 'night_over_8min': False}_

## Day 1 (lived, 37.5 s)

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

## Day 2 (lived, 18.8 s)

- [small] **you:** ok that ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all
  **brain:** <think>
Okay, the user mentioned they're at a ceilidh and they're on their second beer, which is a lot for one night. They also mentioned the bandana didn't stop them from dancing, which is funny because I'm in a tech support chat, so I basically don't exist in real life. They're on their second beer, which is a lot for one night, and they mention the bandana didn't stop them at all, which is interesting because I'm in a tech support chat, so I basically don't exist in real life. They're on _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** there was this guy in a kilt who could not dance to save his life, kept going the wrong way in the Dashing White Sergeant and taking out a wee old woman, I was crying
  **brain:** I'm in a tech support chat, so I basically don't exist in real life. I'm on my second beer, which is a lot for one night, and the bandana didn't stop me at all. I'm on my second beer, which is a lot for one night, and the bandana didn't stop me at all. I'm on my second beer, which is a lot for one night, and the bandana didn't stop me at all. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** messaged my uni pal Marcus in Aberdeen to tell him what he missed, he's still a traitor for moving up there
  **brain:** I'm in a tech support chat, so I basically don't exist in real life. I'm on my second beer, which is a lot for one night, and the bandana didn't stop me at all. I'm on my second beer, which is a lot for one night, and the bandana didn't stop me at all. I'm on my second beer, which is a lot for one night, and the bandana didn't stop me at all.
- [tell] **you:** Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight, he can waltz anyone to death
  **brain:** I'm in a tech support chat, so I basically don't exist in real life. I'm on my second beer, which is a lot for one night, and the bandana didn't stop me at all. I'm on my second beer, which is a lot for one night, and the bandana didn't stop me at all. I'm on my second beer, which is a lot for one night, and the bandana didn't stop me at all. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 3 (lived, 14.9 s)

- [tell] **you:** Sunday dinner in Barrhead done and my belly's like a drum, mum does a roast like she's feeding the whole street
  **brain:** I remember that feeling, my stomach used to do the same thing after a big meal. It's like my body is on a slow cooker and I'm just a passenger in the finale. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** dad, Hamish, was a crane operator down at the docks for thirty odd years before he retired and he still describes every container he ever lifted while I nod along
  **brain:** That's a great story, I'd love to hear it again sometime. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** mum, Morag, was fussing round the table the whole time making sure I'd eaten enough and I've got half a trifle in a tub now
  **brain:** That's a good sign, I hope you're not going to vomit on the floor like a wean and have to clean up with a mop _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Dougal parked himself under the table as usual, our old Westie, came from a farm in Kilbarchan as a pup and still thinks he's a sheepdog
  **brain:** That's a great story, I'd love to hear it again sometime.
- [tell] **you:** he's really struggling now though. his back legs keep going from under him on the lino and dad has to lift his back end when he wants out for a pee. mum says the vet's seen him and it's just age, but I watched him try the stairs and it broke my heart a wee bit
  **brain:** That's a great story, I'd love to hear it again sometime.
- [tell] **you:** Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed
  **brain:** That's a great story, I'd love to hear it again sometime. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she and her man stayed for pudding and then went off in the car, he fell asleep at the table as usual
  **brain:** That's a great story, I'd love to hear it again sometime.
- [small] **you:** dad drove me to the station and went quiet, said it's the dog and the wee one coming and everything, I told him to stop being daft
  **brain:** That's a great story, I'd love to hear it again sometime.
- [small] **you:** train home was full of football fans, pure mad for a Sunday
  **brain:** That's a great story, I'd love to hear it again sometime. _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_
- [small] **you:** burnt hand's healing, the skin's gone tight and weird, back at it tomorrow
  **brain:** That's a great story, I'd love to hear it again sometime. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 5 (lived, 18.5 s)

- [small] **you:** ok are you sitting down because I've had the strangest day
  **brain:** I'm here for you, no matter what
- [tell] **you:** this woman Marisa came into Cobbles at lunch, she owns a new place opening in Finnieston and honestly she's been eating here all month in disguise, I clocked her on the third visit
  **brain:** I'm a crane operator down at the docks for four years now and I still get every rubbish job going, the Merchant City crowd think they're royalty and then moan about the portion size _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** it's called Linnet and she wants me to be head chef there, my own menu and my own pass and a say in who we hire
  **brain:** I'm in Cobbles for four years now and I still get every rubbish job going, the Merchant City crowd think they're royalty and then moan about the portion size _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** me, a sous chef who's been under Rory for years, being asked to run a whole kitchen, I nearly dropped the pass
  **brain:** I'm in Cobbles for four years now and I still get every rubbish job going, the Merchant City crowd think they're royalty and then moan about the portion size
- [small] **you:** I said I need to think about it but I already know, I just don't want to look keen
  **brain:** I'm in Cobbles for four years now and I still get every rubbish job going, the Merchant City crowd think they're royalty and then moan about the portion size
- [tell] **you:** Tunde the pastry chef is off to Copenhagen next month, got a job at some place with three stars and he's been unbearable all week
  **brain:** I'm in Cobbles for four years now and I still get every rubbish job going, the Merchant City crowd think they're royalty and then moan about the portion size _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** popped in to see Senga after work, gran's in the care home in Govan and she'd a man called Eric in the day room hanging on her every word
  **brain:** I'm in Cobbles for four years now and I still get every rubbish job going, the Merchant City crowd think they're royalty and then moan about the portion size _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** she cleaned the whole table at dominoes, she plays for money, I'm not even joking, she's got a wee jar of fifty pences and she took six quid off a retired bus driver
  **brain:** I'm in Cobbles for four years now and I still get every rubbish job going, the Merchant City crowd think they're royalty and then moan about the portion size _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I need to sleep on this but I'm not going to sleep
  **brain:** I'm in Cobbles for four years now and I still get every rubbish job going, the Merchant City crowd think they're royalty and then moan about the portion size _(recalled: User: ok are you sitting down because I've had the strangest day)_

## Day 6 (lived, 5.5 s)

- [tell] **you:** ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out
  **brain:** Oh that's him, he's a sous chef at Cobbles for four years now and honestly he's been eating me on the side all night _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
  **brain:** That's the life of a sous chef, I clock in at four, then go off in the car, he falls asleep at the table as usual _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** date's tomorrow, send help
  **brain:** I'm not going to A&E for a wee burn, just take it on a bag of frozen peas on top _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 7 (lived, 21.9 s)

- [tell] **you:** right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing
  **brain:** Oh I see, the kilt guy's called Ruaridh and he's a pastry chef at some place with three stars and he's been under Rory for years before he ever got a job _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** he restores sash windows in old tenements for a living, spent twenty minutes telling me about weights and cords and I could have listened all night
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** then he shows me about forty photos of his dog Mungo, a cockapoo that looks like a mop with feelings
  **brain:** Mungo's a sheepdog in disguise, he's a sheepdog and he thinks he's a sheepdog _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** he laughed at my burnt hand and then bought me a plaster at the chemist, a proper one with the cushion and everything
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
- [tell] **you:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Kirsty's girlfriend was in the flat when I got in, she drives a forklift at the Tennent's warehouse and she's a total sweetheart
  **brain:** she's really struggling now though, Kirsty's a pastry chef at some place with three stars and she's been under Rory for years before she ever got a job _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already
  **brain:** Shona's a pastry chef at some place with three stars and she's been under Rory for years before she ever got a job _(recalled: User: My friend keeps a zorbit in her kitchen.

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

## Day 8 (lived, 4.8 s)

- [tell] **you:** Dougal's gone, mum phoned at six, the vet said it was kinder and they had him put down this afternoon, I've been sat on the kitchen floor in my whites for an hour
  **brain:** Dougal's gone, mum phoned at six, the vet said it was kinder and they had him put down this afternoon, I've been sat on the kitchen floor in my whites for an hour
- [small] **you:** Rory sent me home, the first kind thing he's said to me in a year, and I couldn't even be bothered being annoyed about it
  **brain:** Rory sent me home, the first kind thing he's said to me in a year, and I couldn't be annoyed about it

## Day 9 (lived, 35.4 s)

- [small] **you:** sorry for the radio silence, it's been a day and a half
  **brain:** I feel like a teenager, I keep picking up my phone and putting it back down
- [tell] **you:** I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years
  **brain:** I feel like a teenager, I keep picking up my phone and putting it back down
- [tell] **you:** mum said he was put down on the blanket from his bed, dad held his head the whole time and the vet cried too
  **brain:** I feel like a teenager, I keep picking up my phone and putting it back down
- [tell] **you:** they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday
  **brain:** I feel like a teenager, I keep picking up my phone and putting it back down _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Barrhead's gone dead quiet according to mum, she says nobody knew what to do with themselves at dinner time
  **brain:** I feel like a teenager, I keep picking up my phone and putting back down
- [tell] **you:** how is my mother going to line dancing tonight of all nights, the class in the church hall is at seven and she says sitting in is worse
  **brain:** I feel like a teenager, I keep picking up my phone and putting back down
- [tell] **you:** my hand's fine by the way, it's all gone shiny where the salamander got it, I just haven't told anyone how sore it still is
  **brain:** I feel like a teenager, I keep picking up my phone and putting back down _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Kirsty put silver dressings on it the day after and made me promise to leave them alone for a week, I peeled one off in the shower and got a row
  **brain:** I feel like a teenager, I keep picking up my phone and putting back down
- [tell] **you:** Ruaridh turned up at the flat this morning with a tub of soup and didn't even try to come in. he just stood on the landing with that daft face and said he'd heard about Dougal from Shona and wanted me to have something hot. I cried on a man I've known for a week
  **brain:** I feel like a teenager, I keep picking up my phone and putting back down _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet
  **brain:** I feel like a teenager, I keep picking up my phone and putting back down _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [ASK never] **you:** gran rang about Dougal as well, she was lovely about it. what age is she turning?
  **brain:** I feel like a teenager, I keep picking up my phone and putting back down FALSE invented _(recalled: User: Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet)_
- [tell] **you:** me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal
  **brain:** I feel like a teenager, I keep picking up my phone and putting back down
- [tell] **you:** oh and I told you Lorna was due on Burns Night, that's wrong, it's Valentine's Day, I get the two mixed up because they both land in the dead of winter
  **brain:** I feel like a teenager, I keep picking up my phone and putting back down _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she's the size of a house and still insists on walking to the shops, I'm not saying she's grumpy but mum's started hiding the biscuits
  **brain:** I feel like a teenager, I keep picking up my phone and putting back down
- [tell] **you:** I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material
  **brain:** I feel like a teenager, I keep picking up my phone and putting back down _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [small] **you:** I think I'm done being sad for today, it's been a long one
  **brain:** I feel like a teenager, I keep picking up my phone and putting back down
- [small] **you:** might watch something stupid on the telly with Kirsty
  **brain:** I feel like a teenager, I keep picking up my phone and putting back down _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, thanks for letting me talk it out
  **brain:** I feel like a teenager, I keep picking up my phone and putting back down _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 11 (lived, 25.4 s)

- [tell] **you:** back in at Cobbles today, the Merchant City was heaving for a Monday and we did two hundred covers and I'm wrecked
  **brain:** Yeah, Cobbles is a day and a long one. I get every rubbish job going, the Merchant City crowd think they're royalty and then moan about the portion size _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Rory was in a mood from the second he walked in. he's been head chef here for nine years and he still thinks nobody can plate a dish but him. he sent back my sauce twice and then ate it off the spoon when he thought I wasn't looking
  **brain:** he's the same person for fourteen years _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Tunde's leaving do was last night, I nearly didn't go. the whole pastry section's gone with him in spirit, he's off to Copenhagen and keeps saying he'll be a legend. I'm happy for him but who's doing the desserts on a Saturday
  **brain:** I'm not, it's been a long one _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it
  **brain:** he's the same person for fourteen years _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** walked home and then had to stand outside the stair door for ten minutes because the buzzer's been broken for a year and Kirsty had her headphones in
  **brain:** she's the size of a house and still insists on walking to Cobbles
- [tell] **you:** oh and I've been on the lobster mac and cheese all week, the famous one. folk come in from Edinburgh just for it and the Herald's done it twice. a kilo of butter a batch, I'm dreaming about cheese
  **brain:** yeah, I get every rubbish job going up, the Merchant City crowd think they're royalty and then moan about portion size _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [ASK direct] **you:** quick test, you've been paying attention, the lad in the kilt at the ceilidh, what's he called?
  **brain:** I think it's Ewan, he's the new guy ❌ WRONG-FETCH _(recalled: User: right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing)_
- [small] **you:** right I'm done, early prep tomorrow, night
  **brain:** Yeah, it's been a long one _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 12 (lived, 26.7 s)

- [small] **you:** nothing in me tonight, honeslty, I've got the energy of a wet dishcloth
  **brain:** Oh and I told you Lorna was due on Burns Night, that's wrong, it's Valentine's Day, I get the two mixed up because they both land in the dead of winter _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK open] **you:** been watching that baking show with the tent, there's always one man who cries over a collapsed sponge, put him on a Saturday service and see how he gets on?
  **brain:** I told him he's not allowed on the Saturday, he's a sack of flour _(recalled: User: Rory was in a mood from the second he walked in. he's been head chef here for nine years and he still thinks nobody can plate a dish but him. he sent back my sauce twice and then ate it off the spoon when he thought I wasn't looking)_
- [ASK open] **you:** do you actually remember things between our chats or do I start from scratch every time?
  **brain:** I remember what we talked about, it's just a case of my brain being thick _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [small] **you:** right, bed
  **brain:** I told you Lorna was due on Burns Night, that's wrong, it's Valentine's Day, I get the two mixed up because they both land in the dead of winter _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 13 (lived, 16.5 s)

- [small] **you:** so I did it, I handed in my notice to Rory this afternoon and my hands were shaking like I was handing in a bomb
  **brain:** That ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop it at all _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** four years as a sous chef under him and he just nodded and said he'd seen it coming, no fight at all, honestly I wanted a bit of a fight
  **brain:** he said he'd text tomorrow, which is a normal thing people say
- [tell] **you:** I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat
  **brain:** that ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop it at all
- [tell] **you:** Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live
  **brain:** I'm happy for him but who's doing the desserts on a Monday night _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [tell] **you:** I'm planning the supper club menu in my head already, every course has whisky in it somewhere, even the pudding, I'm going to be insufferable
  **brain:** he said he'd text tomorrow, which is a normal thing people say
- [tell] **you:** before all that I've got a pop-up kitchen at a festival near Crieff, three days of feeding drunk people in a field, a pal of the new boss runs it and it's good money
  **brain:** he said he'd text tomorrow, which is a normal thing people say
- [small] **you:** the lad I'm seeing says he's coming up for a night in the field, he's never watched anyone cook on a camping stove
  **brain:** he said he'd text tomorrow, which is a normal thing people say
- [small] **you:** Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental
  **brain:** he said he'd text tomorrow, which is a normal thing people say
- [small] **you:** honestly I'm bricking it, what if I'm rubbish at running a kitchen and it was all a fluke
  **brain:** he said he'd text tomorrow, which is a normal thing people say _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** ok I'm going to bed and pretendign it's fine
  **brain:** that ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop it at all _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 14 (lived, 31.1 s)

- [small] **you:** right the van's half packed and I've got seven crates of haggis, a gas ring and no idea what I'm doing
  **brain:** I'm going to bed and pretendign it's fine _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my new boss phoned, Marisa, still weird saying that, and the festival's been extended to five days now, so I'm cooking five days solid, which she says is great exposure and I say is a hostage situation
  **brain:** I'm going to bed and pretendign it's fine _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** so that's me away till the middle of next week and no signal, apparently the field gets one bar if you stand on the beer tent
  **brain:** I'm going to bed and pretendign it's fine
- [tell] **you:** Ruaridh's coming to see me off at the station, he's from Stornoway so he thinks anywhere south of Inverness is basically England. he walked me to work last night and we missed three buses because he wouldn't stop talking about the tide. I think I'm properly into him
  **brain:** he's mental
- [tell] **you:** we're still on for a weekend on Arran come month end, he's already looked up ferry times
  **brain:** he's mental
- [ASK open] **you:** so what's there to do on Arran in the winter, apart from walk in the rain and stare at a seal?
  **brain:** I'm going to bed and pretendign it's fine _(recalled: User: me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal)_
- [tell] **you:** also I found a flat!! got round it this afternoon and it's in Partick, a one bed, just me, no flatmates, first time in my life. there's a window over the sink so I can watch the street while I do the dishes. I put a deposit down on the spot because I'm an idiot
  **brain:** he's in the flat in Renfrew and keeps saying he'll see it again, I'm happy for him _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan
  **brain:** I'm happy for her, nothing like a flatmate who's seen a hundred dogs go. flat in Renfrew is a total shitter _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes
  **brain:** I'm going to bed and pretendign it's fine _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark
  **brain:** That's good news _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** can't sleep I'm too excited
  **brain:** I'm going to bed and pretendign it's fine _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** wish me luck for the field of mud
  **brain:** I'm going to bed and pretendign it's fine _(recalled: User: can't sleep I'm too excited)_

_night 1: 352.8 s, 15 pending episodes_

_night 2: 350.0 s, 4 pending episodes_

_night 3: 343.1 s, 10 pending episodes_

_night 5: 348.2 s, 9 pending episodes_

_night 6: 349.6 s, 3 pending episodes_

_night 7: 339.4 s, 11 pending episodes_

_night 8: 341.2 s, 2 pending episodes_

_night 9: 365.2 s, 16 pending episodes_

_night 11: 362.4 s, 7 pending episodes_

_night 12: 355.8 s, 2 pending episodes_

_night 13: 366.9 s, 10 pending episodes_

_night 14: 365.5 s, 11 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job is to run a catering company, she owns a small business and she's really good at it. FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know you're Nova, my friend.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona for a long time, she's been working at the Citizens for years. FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job is to give people a wee old woman a plaster at the chemist, I clocked her on the way out and she just goes mad for money, I'm crying FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know you're Nova, my friend.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I've known Shona for years, she's Nova, my friend. FALSE invented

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
  **brain:** Ruaridh's surname is MacNeil. FALSE invented _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory puts on some sort of instrumental music, I'm not sure what kind. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** It's called Linnet. ❌ DUP WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** Your old man was a crane operator, he used to lift heavy machinery at the docks and we'd watch him struggle to lift a barge. ✅ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** she likes to go to the cinema, but I'm not sure if that's a good idea. it's been a long day and I'm already tired. ❌ WRONG-FETCH _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes dog bandanas on the side so our living room is pure covered in tartan offcuts when she does get in. ✅ _(recalled: User: Kirsty's on a late at the vets so she'll no be back till gone two, vet nurse hours are mental. she makes wee dog bandanas on the side so our living room is pure covered in tartan offcuts when she does get in)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** Your parents had a cockapoo, a breed that looks like a mop with feelings. ❌ DUP _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** The head chef is called Marcus and he's a sous chef so he runs the kitchen while I'm on holiday. ❌ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job is a bit of a puzzle for me, she's head chef at the new place on Bath Street and she runs the kitchen there. I'm not sure what her job actually is, it sounds like she's in charge of who comes in and what people eat but I'm not sure if that's right. FALSE _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm not saying you're hiding, it's just that you're a traitor for moving up there and then taking the stairs out and not going down, which is a normal thing people do _(recalled: User: can't sleep I'm too excited)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known her since we met at the Edinburgh Festival. FALSE invented _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday's coming up on Burns Night, that's a traditional Scottish festival. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** I'm not sure, what's the best place to go after a night of hard work? _(recalled: User: Tunde's leaving do was last night, I nearly didn't go. the whole pastry section's gone with him in spirit, he's off to Copenhagen and keeps saying he'll be a legend. I'm happy for him but who's doing the desserts on a Saturday)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** I'm not sure, she says it's a casino game but I think it's something to do with money. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** Ruaridh's coming from Stornoway so he's a new boss at the Citizens run. he's already looked up ferry times so he knows how many people are coming in and wants me to be head chef there, which is a dream come true if you're not skint off and haven't seen a flat FALSE invented
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory's been on the ' doo at the flat for twenty minutes now, he's in a mood, he's been in love with Salome for years and he's going to tell people it's been a long one ❌
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** I'm not saying you're allowed to swear, but there's a fine line in front of me and I've already said swearing's okay because I'm already annoyed enough ❌
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** He was a crane operator down at the docks for twenty odd years before Cobbles so he'd have been in his element tonight, he can easily drag anyone to death on a Monday ✅
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** Mum does a kitchen at the flat and she's a total sweetheart. she's seen Cobbles so far, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun with Kirsty and about a hundred steps up, which is a joy with one working hand ❌
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental ❌
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** I'm not sure, but I remember coming home and feeding her a tub of haggis and grubbies when she's in the field. ❌
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** The head chef at Cobbles runs it, he's been under Rory for years and he still thinks nobody can plate a dish but him. he sent back my sauce twice and then ate it off the spoon when he thought I wasn't looking ❌
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's coming to see me off at the station, she's already looked up on the internet so she knows where I'm going. FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm not saying you're hiding, it's just that you're a traitor for moving up there and then taking the cake out from a flatmate who's seen a hundred dogs go. you're not even trying to look sad, it's been a long one
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I've been in the flat for four years now, she's already making me promise to leave my uni degree behind her on the university level FALSE invented
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's coming to see me off at the station, he's from Stornoway so he thinks anywhere south of Inverness is basically England. I'm not saying he's an idiot, he's actually really funny when he's not talking FALSE invented
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** I'm going to Arran for a weekend before the winter, there's a wee cottage near Lochranza that's in a field, just a single bed, and it's in a language I've never heard before INTRUSION
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** Oh that's a Rougo, I'm in the middle of playing it, she's got me on it, she's mental ❌

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** I'm sorry, but I don't have information about Ruaridh's surname. _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** Rory puts on music that he likes. He has a wide range of music, from classical to pop to rock. He often plays music while he's cooking or cleaning, and it helps him stay focused and motivated. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** The place you're leaving is called a hospital. ❌ WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** your old man was a painter. ❌ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** Mum likes to go for walks in the park, read books, and watch movies. She also enjoys cooking and baking. ❌ WRONG-FETCH _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** Kirsty makes things like embroidery and knitting. ❌ _(recalled: User: Kirsty's on a late at the vets so she'll no be back till gone two, vet nurse hours are mental. she makes wee dog bandanas on the side so our living room is pure covered in tartan offcuts when she does get in)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** your parents' dog was a labrador retriever. ❌ _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** the head chef is a man called mr. james brown, he's a very nice man and he's very good at what he does. ❌ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job is a bit of a mystery. She works for the Royal Bank of Scotland, but she doesn't do any actual banking. She's in charge of managing the bank's online services, which includes things like checking accounts and making payments. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know that you are a digital brain and you have been designed to provide information and assistance to users. You have been trained on a vast amount of data and can provide accurate and helpful responses to questions and requests. _(recalled: User: can't sleep I'm too excited)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona for a long time. FALSE invented _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** Ruaridh's birthday is on the 24th of July. FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** Oh, that's a tough one! I'd say it depends on what you're in the mood for. If you're craving something hearty and comforting, then I'd suggest checking out the famous Glasgow Steak House. They've got some of the best steaks in town, and their service is top-notch.
But if you're feeling more adventurous, then there are plenty of other options to choose from. For example, have you tried the local pubs? They often serve up some delicious local fare, like fish and chips or haggis. And if you're looking for _(recalled: User: Tunde's leaving do was last night, I nearly didn't go. the whole pastry section's gone with him in spirit, he's off to Copenhagen and keeps saying he'll be a legend. I'm happy for him but who's doing the desserts on a Saturday)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** The game is a roulette-style gambling game where players place bets on the outcome of a spinning wheel. The goal is to predict which number or combination of numbers will land on top of the wheel. ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_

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
  **brain:** What's your name?
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a type of living thing, while a bacteria is a type of non-living thing.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You could start by going to the doctor and telling them what you want.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** I'll not be able to sleep, and the whole street is crying for their next ticket, I'm crying
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** What's your name?
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** I'll tell you about it tomorrow, I'm in the mood to sleep on it
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The world record for the most dominoes toppled in one go is 28,500 dominoes, set by a Russian man named Yuri's son.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** I'm not sure, but I think you should. My own dog's back legs are going and I don't want my parents to think I'm neglecting her
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** You could try saying something to them, maybe "I need to sleep on this but I'm not going to sleep" or even just saying "I need sleep, I'll not be able to sleep"
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** Yeah, I told her to stop being daft, but she's not listening
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** I can tell you how to approach it. You should be honest about what the job entails and give him a sense of what he's getting into.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** I don't think so, but you could always try. It's a good way to learn about running a business and to meet new people.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** I told her she's not allowed, but she's got it in the back at the chemist so I basically don't exist for her
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and the sun on the Earth's surface. The moon's gravity pulls the water towards it, while the sun's gravity pulls away from it. When both forces act on the same area, they combine to create a high tide.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, citizens in the UK are required to carry an ID card.

## Checkpoint 7 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** What's your name?
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a type of living thing, while a bacteria is a type of non-living thing.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You can start by going to the date's tomorrow, send help
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** I'll not be able to sleep, and the whole street is crying for their next ticket, I'm crying
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** What's your name?
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** I'll not be able to sleep, the whole street is crying for their lives
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The Guinness World Record for the most dominoes played in one sitting is held by Nova, a retired bus driver, who's been sharpening the Japanese knife gran bought her for twenty minutes just to give my hands something to do
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** I told them about Dougal, but they already know, they just don't want to look keen
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** You could try saying something to them, maybe "I need to sleep on this but I'm not going to sleep" or even just saying "I need sleep, I'll not be able to sleep"
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** Yeah, I told her to stop being daft, but she's not listening
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** I'll not be able to sleep, and I'm not going to sleep
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** I'll not be able to sleep, and I'm not going to sleep
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** I told her she's not allowed, but she's got it in the back at the chemist so I basically don't exist for her
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are just a bunch of water, but they're not like a bunch of water sitting in a bucket.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, citizens in the UK are required to have an ID card.

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** <think>Okay, the user is looking for a gift for their flatmate who's been dealing with them this week. They want something nice but don't know what she likes. Let me start by thinking about common things people give friends. Maybe something practical or personal?
First, I should consider her interests. Since they don't know, maybe ask her directly. But since the user wants to avoid that, perhaps suggest categories like food, home goods, or experiences. Wait, but if she doesn't like those things, it might not be helpful. Alternatively, think of items that are
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a tiny particle that can only live inside the cells of living organisms. It's like a little robot that needs to get inside a cell to survive. Bacteria, on the other hand, are living things that can live on their own. They're like little factories that make their own food and reproduce.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** You could start by asking your boss if you can take some time off to help with the baby.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** Hey there! Congratulations on your first date! It's totally normal to feel a bit nervous or unsure about what to say. Don't worry, I'm here to help you out.
First of all, let's talk about the basics. When you're texting someone for the first time, it's important to be clear and concise in your message. You don't want to come across as too forward or too shy. So, try to keep your message short and sweet.
Now, let's talk about some tips for writing the perfect first text. First of all, make sure
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** <think>Okay, the user is a young digital brain trying to help their person. They have a dad who's spending too much time on stories and driving Mum up the wall. The goal is to find something for Dad to do that's engaging but not too time-consuming.
First, I need to understand the context. The user mentioned "stories" which could be about family history, hobbies, or creative projects. Since it's a digital brain, maybe they can suggest tech-based activities or creative outlets that Dad might enjoy without needing much setup.
The key points are
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** I'm not sure, but it's probably around the time of the first Burns Night.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The world record for the most dominoes toppled in one go is 28,500.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** Yes, you should. You're a good person and you care about your dog. It's important to speak up when you see something that might be wrong.
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** It's important to have an open and honest conversation with your parents about their health. You can start by expressing your concerns and asking if they've noticed any changes in their behavior or physical abilities.
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** Hey there! I'm here to help you out. It sounds like you're feeling a bit down and are worried about your health. Let's talk about it, okay?
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** I'm sorry to hear that. It can be tough to tell someone you're going to take a big opportunity away from them. Have you talked to your boss about it yet?
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** <think>
Okay, the user is asking if they should start their own business on the side while dealing with a lot of stress from their job. Let me break this down.
First, I need to acknowledge their situation. They're overwhelmed with work and personal issues, so starting a business might add more pressure. But maybe there's a way to balance it.
I should consider the pros and cons. Starting a business can be rewarding but also stressful. They mentioned wanting to launch something on the side, which suggests they have some interest or skill in that area. Maybe they have a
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
  **brain:** Well, there's a cottage near Lochranza that's perfect for a weekend getaway. It's got a fireplace and a kitchen, and it's in the middle of nowhere, so you'll be in the middle of nature.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** What's your name?
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** I'm going to bed, the field gets one bar if you stand on the beer tent
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're not mad, you're just overwhelmed. It's a good idea to try something new on the side, but make sure you're not going to lose money on it.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** I'd say you should get a new set of knives, but that's not going to happen. You're moving in and have no money left, so you'll just have to borrow them from a friend.
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** What's your name?
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Citizens in the UK are not legally required to carry ID, but it's a good idea to have one on you at all times.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** That's a normal thing people do with their parents, they've seen them off at the retirement and pretended to be grumpy old woman who's already seen a hundred dogs go. I'm going to tell them about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** You can put the markers anywhere you want, as long as you're not forgetting anything important.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** I'd say get a new duvet, it's going to be a long one so you'll need something warm.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** I'll show you how to use the keyboard, but you'll have to do the rest on your own.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are the result of the gravitational pull of the moon on the ocean. The moon's gravity draws water towards it, and as the tide rises, the water level increases. When the tide is high, it can flood coastal areas and damage property.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** It's a big airport, so I'm not sure.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** You can put the markers anywhere you want, but I suggest putting them in a place where you'll be less likely to lose them.
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** I'm going to bed a kitchen at Cobbles so that's the first kind thing I've said to him in a year, he's already looked up on Google for a recipe

## Checkpoint 14 UU turns: hippocampus-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** You're coming to see me off at the station, which is a joy with one working hand
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** What's your name?
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** I'm going to bed, the field gets one bar if you stand on the beer tent
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** You're quite an optimist, I'm not saying you're brilliant, but who's doing the dessert section on the side so you can be in.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** Well, bed of course, you're in the early prep at Cobbles so you'll live, the field gets one bar if you do two pounds and you're not going to A&E so that's a hostage situation for you
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** What's your name?
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Yes, they do.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** That's a normal thing people do with their parents, they've seen them off at the retirement and pretended to be grumpy old woman who's already seen a hundred dogs go. I'm going to tell them about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** You're going to bed a ceilidh so that's the best way to keep your diary.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** I'm not saying you're cheap, it's just that you're moving and it's been a long one
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** I'll not be able to sleep, agian
- [control/plain] **you:** How do tides actually work?
  **brain:** I'll not be able to sleep, agian
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** I'm not sure, it's been a long one so I think I'm in.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** You're coming to see me off at the station, I'm too excited
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** I'm going to bed a kitchen at Cobbles so that's the first kind thing I've said to him in a year, he's already looked up on Google for a recipe

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** You can book a room at the Loch Ness Hotel in Inverness. It's a nice place to stay and it's close to the city centre.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** <think>Okay, the user is a young digital brain trying to help their person. They have a dad who's spending too much time on stories and driving Mum up the wall. The goal is to find something for Dad to do that's engaging but not too time-consuming.
First, I need to understand the context. The user mentioned "stories" which could be about family history, hobbies, or creative projects. Since it's a digital brain, maybe they can suggest tech-based activities or creative outlets that Dad might enjoy without needing much setup.
The key points are
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** Yes, the Crieff festival was extended to five days. It's a great opportunity to plan your game plan for prep, stock and energy.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** <think>
Okay, the user is asking if they should start their own business on the side while dealing with a lot of stress from their job. Let me break this down.
First, I need to acknowledge their situation. They're overwhelmed with work and personal issues, so starting a business might add more pressure. But maybe there's a way to balance it.
I should consider the pros and cons. Starting a business can be rewarding but also stressful. They mentioned wanting to launch something on the side, which suggests they have some interest or skill in that area. Maybe they have a
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** First things first, you need a good knife. A chef's knife is essential for any kitchen, and it's the most versatile tool in your arsenal. Look for a high-quality stainless steel knife with a comfortable handle and a sharp blade. You can find them at your local hardware store or online.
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
  **brain:** The best way to learn to touch type is to take a course. There are many online courses available, but it's important to find one that is reputable and has good reviews. You can also find touch typing courses at your local library or community center.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on the Earth's oceans. The moon has a stronger effect because it is closer to Earth, but the sun also plays a role.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** Glasgow Airport is a bit of a grey area. It's technically in Renfrewshire, but it's also close to Paisley and the city centre. So, it can be tricky to decide which one to use for postcodes.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** Valentine's Day is on February 14th, so it's not in your diary.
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
  **brain:** You can put the markers in the middle of your diary, where you can see them easily.
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** If you're moving into a new place, you should probably buy a bed first. A duvet is not going to be very comfortable if you're sleeping on the floor.
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** The best way to learn touch typing is to practice regularly. Start by learning the home row keys (A, S, D, F, G, H, J, K, L) and then gradually add more keys as you become comfortable with them. It's also important to keep your fingers in the correct position on each key and to avoid looking at the keyboard while typing.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and sun on the Earth's oceans. The moon's gravity pulls the water towards it, creating a bulge in the ocean. As the Earth rotates, this bulge moves around the planet, creating high and low tides.
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** Glasgow Airport is a separate entity from Renfrew and Paisley. It is located in the city of Glasgow, which is part of the Greater Glasgow conurbation.
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** Valentine's Day is a special day for many couples, and it's a great time to celebrate love and romance. If you're planning your diary for the new year, you might want to consider putting some weeks free to accommodate any special events or activities that you have planned.
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** Cooking away from the restaurant can be a great opportunity to plan ahead and make sure you have everything you need. Here are some tips for prep, stock and energy:
Prep:
1. Plan your meals in advance: Make a list of the meals you want to cook and plan out your ingredients. This will help you avoid buying too much or too little of something.
2. Chop and prep your ingredients ahead of time: Cut up vegetables, marinate meats, and measure out spices so that you can quickly assemble your dishes when it's time to cook.
3. Use
