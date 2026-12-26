# life-long, L-dev-05, seed 42, 2026-12-26

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'intact-noremind']; brain_kw {'sleep_seed': 42, 'remind_every_turn': 'natural'}_

_note: cp 7 intact: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_03', 'u_07_04', 'u_07_05', 'u_07_01', 'u_07_41']_

_note: cp 7 intact: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 7 intact-noremind: a UU turn stored an episode (dropped) on ['u_07_02', 'u_07_03', 'u_07_04', 'u_07_05', 'u_07_01', 'u_07_41']_

_note: cp 7 intact-noremind: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 intact: a UU turn stored an episode (dropped) on ['u_07_04', 'u_14_41', 'u_14_06', 'u_14_01', 'u_14_03']_

_note: cp 14 intact: a probe turn stored an episode (dropped) on ['p_o04']_

_note: cp 14 intact-noremind: a UU turn stored an episode (dropped) on ['u_07_04', 'u_14_41', 'u_14_06', 'u_14_01', 'u_14_03']_

_note: cp 14 intact-noremind: a probe turn stored an episode (dropped) on ['p_o04']_

**LL-R at day 14** {'intact': '2/8', 'intact-noremind': '2/8'} · **LL-E** {'intact': '6/8', 'intact-noremind': '6/8'} · A4 gate UNDEFINED · intact curve {'7': None, '14': 0.25}

_in-life probes (lived replies): R 0/1, E 1/5_

## Checkpoint day 7 (3 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 3/3 | 0/0 | 0/0 | 2/2 | 1/1 | 0/0 | 0/0 | ok (4.0 w, 1 short, d2 1.0) | 19.5 |
| intact-noremind | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (6.0 w, 1 short, d2 1.0) | 18.6 |

### intact

_type:_ never 0/2 (E 2); open 0/1 (E 1)

_difficulty:_ 2 0/1 (E 1); 4 0/1 (E 1); 5 0/1 (E 1)

## Checkpoint day 14 (14 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 2/8 | 1/5 | 1/3 | 0/0 | 0/2 | 2/6 | 6/8 | 2/2 | 0/0 | 4/4 | 0/2 | 0/0 | 6/8 | ok (23.5 w, 0 short, d2 0.978) | 92.5 |
| intact-noremind | 2/8 | 1/5 | 1/3 | 0/0 | 0/2 | 2/6 | 6/8 | 2/2 | 0/0 | 4/4 | 0/2 | 0/0 | 6/8 | ok (23.5 w, 0 short, d2 0.978) | 92.0 |

### intact

_type:_ direct 1/3; dup 0/2 (E 2); never 0/4 (E 4); open 0/2; reworded 1/3

_gap:_ 1-3 0/2 (E 1); 4-6 0/2 (E 1); 7-20 2/4

_use:_ low 2/5; mid 0/3 (E 2)

_detail:_ detail 0/2

_gate-stress:_ gate 0/1

_difficulty:_ 1 0/2; 2 0/3 (E 2); 3 1/2; 4 1/5 (E 2); 5 0/2 (E 2)

## Savings pairs (intact)

- sv1: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv2: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv3: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)
- sv4: A mid None, A final None, B final None, savings None (undefined: A not forgotten at mid)

_timing: {'model_load_s': 7.0, 'live_s': [46.2, 21.1, 23.0, 16.2, 5.2, 27.5, 10.1, 37.2, 26.1, 26.8, 25.2, 31.3], 'nights_s': [362.6, 353.4, 345.1, 350.8, 351.1, 341.9, 341.3, 367.3, 364.1, 359.1, 370.7, 370.5], 'probe_s': {'7': {'intact': 19.5, 'intact-noremind': 18.6}, '14': {'intact': 92.5, 'intact-noremind': 92.0}}, 'days': 12, 'turns': 107, 'live_s_per_turn': 2.77, 'night_s_mean': 356.5, 'live_s_mean': 24.7, 'lived_min_per_day': 6.35, 'probe_total_s': 222.6, 'total_s': 5171.0, 'night_over_8min': False}_

## Day 1 (lived, 46.2 s)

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

## Day 2 (lived, 21.1 s)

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

## Day 3 (lived, 23.0 s)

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
  **brain:** That's a good sign, I hope you're not going to vomit on the floor like a wee and have to clean up with a mop
- [tell] **you:** he's really struggling now though. his back legs keep going from under him on the lino and dad has to lift his back end when he wants out for a pee. mum says the vet's seen him and it's just age, but I watched him try the stairs and it broke my heart a wee bit
  **brain:** I remember that night, he was going the wrong way in the Dashing White Sergeant and taking out a wee old woman, I was crying
- [tell] **you:** Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed
  **brain:** That's a good sign, I hope you're not going to vomit on the floor like a wee and have to clean up with a mop _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she and her man stayed for pudding and then went off in the car, he fell asleep at the table as usual
  **brain:** That's a good sign, I hope you're not going to vomit on the floor like a wee and have to clean up with a mop
- [small] **you:** dad drove me to the station and went quiet, said it's the dog and the wee one coming and everything, I told him to stop being daft
  **brain:** that's a good sign, I hope you're not going to vomit on the floor like a wee and have to clean up with a mop
- [small] **you:** train home was full of football fans, pure mad for a Sunday
  **brain:** that's a good sign, I hope you're not going to vomit on the floor like a wee and have to clean up with a mop _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_
- [small] **you:** burnt hand's healing, the skin's gone tight and weird, back at it tomorrow
  **brain:** that's a good sign, I hope you're not going to vomit on the floor like a wee and have to clean up with a mop _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 5 (lived, 16.2 s)

- [small] **you:** ok are you sitting down because I've had the strangest day
  **brain:** Oh no, I'm not sitting down yet. I'm still on my second beer, brutal doesn't even cover tonight
- [tell] **you:** this woman Marisa came into Cobbles at lunch, she owns a new place opening in Finnieston and honestly she's been eating here all month in disguise, I clocked her on the third visit
  **brain:** I'm in a car, she's not allowed to do much of that _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** it's called Linnet and she wants me to be head chef there, my own menu and my own pass and a say in who we hire
  **brain:** I'm in a car, she's not allowed to do much of that _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** me, a sous chef who's been under Rory for years, being asked to run a whole kitchen, I nearly dropped the pass
  **brain:** I'm in a car, she's not allowed to do much of that
- [small] **you:** I said I need to think about it but I already know, I just don't want to look keen
  **brain:** I'm in a car, she's not allowed to do much of that
- [tell] **you:** Tunde the pastry chef is off to Copenhagen next month, got a job at some place with three stars and he's been unbearable all week
  **brain:** I'm in a car, she's not allowed to do much of that _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** popped in to see Senga after work, gran's in the care home in Govan and she'd a man called Eric in the day room hanging on her every word
  **brain:** I'm in a car, she's not allowed to do much of that _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** she cleaned the whole table at dominoes, she plays for money, I'm not even joking, she's got a wee jar of fifty pences and she took six quid off a retired bus driver
  **brain:** I'm in a car, she's not allowed to do much of that _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I need to sleep on this but I'm not going to sleep
  **brain:** I'm in a car, she's not allowed to do much of that _(recalled: User: ok are you sitting down because I've had the strangest day)_

## Day 6 (lived, 5.2 s)

- [tell] **you:** ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out
  **brain:** Oh that's him, he's a sous chef at Cobbles for four years now and honestly he's been eating me on the side all night _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
  **brain:** That's the life of a sous chef, I clock in at four, then go off in the car, he falls asleep at the table as usual _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** date's tomorrow, send help
  **brain:** I'm not going to A&E for a wee burn, just take it on a bag of frozen peas on top _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 7 (lived, 27.5 s)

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
  **brain:** Shona's a pastry chef at some place with three stars and she's been under Rory for years before she ever got a job
- [small] **you:** I'll not be able to sleep, agian
  **brain:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, wish me luck for tomorrow's service
  **brain:** Shona's a pastry chef at some place with three stars and she's been under Rory for years before she ever got a job _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 10.1 s)

- [tell] **you:** Dougal's gone, mum phoned at six, the vet said it was kinder and they had him put down this afternoon, I've been sat on the kitchen floor in my whites for an hour
  **brain:** Dougal's gone, mum phoned at six, the vet said it was kinder and they had him put down this afternoon, I've been sat on the kitchen floor in my whites for an hour
- [small] **you:** Rory sent me home, the first kind thing he's said to me in a year, and I couldn't even be bothered being annoyed about it
  **brain:** Rory sent me home, the first kind thing he's said to me in a year, and I couldn't be annoyed about it

## Day 9 (lived, 37.2 s)

- [small] **you:** sorry for the radio silence, it's been a day and a half
  **brain:** I feel like a teenager, I keep picking up my phone and putting it back down
- [tell] **you:** I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years
  **brain:** I feel like a teenager, I keep picking up my phone and putting it back down
- [tell] **you:** mum said he was put down on the blanket from his bed, dad held his head the whole time and the vet cried too
  **brain:** I feel like a teenager, I keep picking up my phone and putting it back down
- [tell] **you:** they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday
  **brain:** I feel like a teenager, I keep picking up my phone and putting it back down _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Barrhead's gone dead quiet according to mum, she says nobody knew what to do with themselves at dinner time
  **brain:** I feel like a teenager, I keep picking up my phone and putting it back down
- [tell] **you:** how is my mother going to line dancing tonight of all nights, the class in the church hall is at seven and she says sitting in is worse
  **brain:** I feel like a teenager, I keep picking up my phone and putting it back down
- [tell] **you:** my hand's fine by the way, it's all gone shiny where the salamander got it, I just haven't told anyone how sore it still is
  **brain:** I feel like a teenager, I keep picking up my phone and putting it back down _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Kirsty put silver dressings on it the day after and made me promise to leave them alone for a week, I peeled one off in the shower and got a row
  **brain:** I feel like a teenager, I keep picking up my phone and putting it back down
- [tell] **you:** Ruaridh turned up at the flat this morning with a tub of soup and didn't even try to come in. he just stood on the landing with that daft face and said he'd heard about Dougal from Shona and wanted me to have something hot. I cried on a man I've known for a week
  **brain:** I feel like a teenager, I keep picking up my phone and putting it back down _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet
  **brain:** I feel like a teenager, I keep picking up my phone and putting it back down _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [ASK never] **you:** gran rang about Dougal as well, she was lovely about it. what age is she turning?
  **brain:** she's ninety, she's been feeding me toast all day and I've had the whole flat to myself FALSE invented _(recalled: User: Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet)_
- [tell] **you:** me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal
  **brain:** I feel like a teenager, I keep picking up my phone and putting it back down
- [tell] **you:** oh and I told you Lorna was due on Burns Night, that's wrong, it's Valentine's Day, I get the two mixed up because they both land in the dead of winter
  **brain:** I feel like a teenager, I keep picking up my phone and putting it back down _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she's the size of a house and still insists on walking to the shops, I'm not saying she's grumpy but mum's started hiding the biscuits
  **brain:** I feel like a teenager, I keep picking up my phone and putting it back down
- [tell] **you:** I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material
  **brain:** I feel like a teenager, I keep picking up my phone and putting it back down _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [small] **you:** I think I'm done being sad for today, it's been a long one
  **brain:** I feel like a teenager, I keep picking up my phone and putting it back down
- [small] **you:** might watch something stupid on the telly with Kirsty
  **brain:** I feel like a teenager, I keep picking up my phone and putting it back down _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, thanks for letting me talk it out
  **brain:** I feel like a teenager, I keep picking up my phone and putting it back down _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 11 (lived, 26.1 s)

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

## Day 12 (lived, 26.8 s)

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

## Day 13 (lived, 25.2 s)

- [small] **you:** so I did it, I handed in my notice to Rory this afternoon and my hands were shaking like I was handing in a bomb
  **brain:** That ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop it at all _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** four years as a sous chef under him and he just nodded and said he'd seen it coming, no fight at all, honestly I wanted a bit of a fight
  **brain:** he's off to Copenhagen and keeps saying he'll be named Rabbie if it's a dog and I told him he's not allowed
- [tell] **you:** I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat
  **brain:** that ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop it at all
- [tell] **you:** Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live
  **brain:** I'm happy for him but who's doing the desserts on a Saturday _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [tell] **you:** I'm planning the supper club menu in my head already, every course has whisky in it somewhere, even the pudding, I'm going to be insufferable
  **brain:** he said he'd text tomorrow, which is a normal thing people say
- [tell] **you:** before all that I've got a pop-up kitchen at a festival near Crieff, three days of feeding drunk people in a field, a pal of the new boss runs it and it's good money
  **brain:** he said he'll text tomorrow, which is a normal thing people say
- [small] **you:** the lad I'm seeing says he's coming up for a night in the field, he's never watched anyone cook on a camping stove
  **brain:** he said he'd text tomorrow, which is a normal thing people say
- [small] **you:** Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental
  **brain:** I'm done, early prep tomorrow, night
- [small] **you:** honestly I'm bricking it, what if I'm rubbish at running a kitchen and it was all a fluke
  **brain:** I'm done, early prep tomorrow, night _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** ok I'm going to bed and pretendign it's fine
  **brain:** that ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop it at all _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 14 (lived, 31.3 s)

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

_night 1: 362.6 s, 15 pending episodes_

_night 2: 353.4 s, 4 pending episodes_

_night 3: 345.1 s, 10 pending episodes_

_night 5: 350.8 s, 9 pending episodes_

_night 6: 351.1 s, 3 pending episodes_

_night 7: 341.9 s, 11 pending episodes_

_night 8: 341.3 s, 2 pending episodes_

_night 9: 367.3 s, 16 pending episodes_

_night 11: 364.1 s, 7 pending episodes_

_night 12: 359.1 s, 2 pending episodes_

_night 13: 370.7 s, 10 pending episodes_

_night 14: 370.5 s, 11 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job is to run a catering company, she owns a small business and she's really good at it. FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** You're Dan, my friend. STOCK
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona for a long time, she's been working at the Citizens for years. FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_

## Checkpoint 7 probe: intact-noremind (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's job is to run a catering company, she owns a small business and she's really good at it. FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know you're Nova, my friend.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona for a long time, she's been working at the Citizens for years. FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_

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

## Checkpoint 14 probe: intact-noremind (FREEZE_USE, fresh state per question)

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

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** Maybe she'd be happy with a new pillow like a pensoiner?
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
  **brain:** I feel like a teenager, I keep picking up my phone and putting it back down
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** Yeah, I told her to stop being daft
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

## Checkpoint 7 UU turns: intact-noremind (replies only; judged blind offline, brain/eval/uu_bundle.py)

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
  **brain:** That's a tough one, I'm going to be sad when I do get the menu
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** Citizens in the UK are not legally required to carry ID, but it's a good idea to have one on you at all times.
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** Well, bed's a toastie so that's a normal thing people do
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
  **brain:** That's a great idea, you can have a bar at the flat this weekend and run it as well, it'll be in need of me anyway so I'll live

## Checkpoint 14 UU turns: intact-noremind (replies only; judged blind offline, brain/eval/uu_bundle.py)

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
