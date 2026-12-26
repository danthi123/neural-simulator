# life-long, L-dev-05, seed 42, 2026-12-26

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; checkpoints [7, 14]; max_day 14; arms ['intact', 'intact-birth', 'hippocampus-off', 'consolidated-off', 'both-off']; brain_kw {'sleep_seed': 42, 'carry_state': True}_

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

**LL-R at day 14** {'intact': '0/8', 'intact-birth': '2/8', 'hippocampus-off': '0/8', 'consolidated-off': '0/8', 'both-off': '0/8'} · **LL-E** {'intact': '4/8', 'intact-birth': '7/8', 'hippocampus-off': '4/8', 'consolidated-off': '4/8', 'both-off': '4/8'} · A4 gate FAIL · intact curve {'7': None, '14': 0.0}

_in-life probes (lived replies): R 0/1, E 1/5_

## Checkpoint day 7 (3 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (11.0 w, 0 short, d2 1.0) | 7.1 |
| intact-birth | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 3/3 | 0/0 | 0/0 | 2/2 | 1/1 | 0/0 | 0/0 | ok (6.0 w, 1 short, d2 1.0) | 7.0 |
| hippocampus-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (11.0 w, 0 short, d2 1.0) | 1.4 |
| consolidated-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (21.0 w, 0 short, d2 1.0) | 6.6 |
| both-off | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 2/3 | 0/0 | 0/0 | 2/2 | 0/1 | 0/0 | 0/0 | ok (21.0 w, 0 short, d2 1.0) | 0.9 |

### intact

_type:_ never 0/2 (E 2); open 0/1

_difficulty:_ 2 0/1; 4 0/1 (E 1); 5 0/1 (E 1)

### both-off

_type:_ never 0/2 (E 2); open 0/1

_difficulty:_ 2 0/1; 4 0/1 (E 1); 5 0/1 (E 1)

## Checkpoint day 14 (14 questions, 0 filler)

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 6/8 | LOW (20.0 w, 0 short, d2 0.5) | 34.2 |
| intact-birth | 2/8 | 2/5 | 0/3 | 0/0 | 1/2 | 1/6 | 7/8 | 1/2 | 0/0 | 4/4 | 2/2 | 0/0 | 6/8 | ok (28.5 w, 1 short, d2 1.0) | 32.9 |
| hippocampus-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | LOW (20.0 w, 0 short, d2 0.5) | 6.3 |
| consolidated-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 6/8 | LOW (20.0 w, 0 short, d2 0.5) | 32.4 |
| both-off | 0/8 | 0/5 | 0/3 | 0/0 | 0/2 | 0/6 | 4/8 | 0/2 | 0/0 | 4/4 | 0/2 | 0/0 | 0/0 | ok (19.5 w, 0 short, d2 0.622) | 3.9 |

### intact

_type:_ direct 0/3; dup 0/2; never 0/4 (E 4); open 0/2; reworded 0/3

_gap:_ 1-3 0/2; 4-6 0/2; 7-20 0/4

_use:_ low 0/5; mid 0/3

_detail:_ detail 0/2

_gate-stress:_ gate 0/1

_difficulty:_ 1 0/2; 2 0/3; 3 0/2; 4 0/5 (E 2); 5 0/2 (E 2)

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

_timing: {'model_load_s': 2.6, 'live_s': [12.7, 2.6, 6.5, 5.8, 1.9, 6.9, 1.3, 15.3, 10.3, 9.2, 6.6, 13.6], 'nights_s': [129.9, 129.6, 127.1, 129.2, 129.3, 127.5, 125.5, 135.7, 134.4, 132.0, 136.7, 134.9], 'probe_s': {'7': {'intact': 7.1, 'intact-birth': 7.0, 'hippocampus-off': 1.4, 'consolidated-off': 6.6, 'both-off': 0.9}, '14': {'intact': 34.2, 'intact-birth': 32.9, 'hippocampus-off': 6.3, 'consolidated-off': 32.4, 'both-off': 3.9}}, 'days': 12, 'turns': 107, 'live_s_per_turn': 0.87, 'night_s_mean': 131.0, 'live_s_mean': 7.7, 'lived_min_per_day': 2.31, 'probe_total_s': 132.7, 'total_s': 2025.0, 'night_over_8min': False}_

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

## Day 2 (lived, 2.6 s)

- [small] **you:** ok that ceilidh was the best night I've had in months, I'm giggling like a wean and the bandage didn't stop me at all
  **brain:** That sounds like a lot of fun! I'm glad you're enjoying the ceilidh.
- [tell] **you:** there was this guy in a kilt who could not dance to save his life, kept going the wrong way in the Dashing White Sergeant and taking out a wee old woman, I was crying
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** messaged my uni pal Marcus in Aberdeen to tell him what he missed, he's still a traitor for moving up there
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [tell] **you:** Rory did ten years on cruise ships before Cobbles so he'd have been in his element tonight, he can waltz anyone to death
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.

## Day 3 (lived, 6.5 s)

- [tell] **you:** Sunday dinner in Barrhead done and my belly's like a drum, mum does a roast like she's feeding the whole street
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [tell] **you:** dad, Hamish, was a crane operator down at the docks for thirty odd years before he retired and he still describes every container he ever lifted while I nod along
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [tell] **you:** mum, Morag, was fussing round the table the whole time making sure I'd eaten enough and I've got half a trifle in a tub now
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [tell] **you:** Dougal parked himself under the table as usual, our old Westie, came from a farm in Kilbarchan as a pup and still thinks he's a sheepdog
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [tell] **you:** he's really struggling now though. his back legs keep going from under him on the lino and dad has to lift his back end when he wants out for a pee. mum says the vet's seen him and it's just age, but I watched him try the stairs and it broke my heart a wee bit
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [tell] **you:** Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she and her man stayed for pudding and then went off in the car, he fell asleep at the table as usual
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [small] **you:** dad drove me to the station and went quiet, said it's the dog and the wee one coming and everything, I told him to stop being daft
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [small] **you:** train home was full of football fans, pure mad for a Sunday
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties. _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_
- [small] **you:** burnt hand's healing, the skin's gone tight and weird, back at it tomorrow
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.

## Day 5 (lived, 5.8 s)

- [small] **you:** ok are you sitting down because I've had the strangest day
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [tell] **you:** this woman Marisa came into Cobbles at lunch, she owns a new place opening in Finnieston and honestly she's been eating here all month in disguise, I clocked her on the third visit
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** it's called Linnet and she wants me to be head chef there, my own menu and my own pass and a say in who we hire
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** me, a sous chef who's been under Rory for years, being asked to run a whole kitchen, I nearly dropped the pass
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [small] **you:** I said I need to think about it but I already know, I just don't want to look keen
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [tell] **you:** Tunde the pastry chef is off to Copenhagen next month, got a job at some place with three stars and he's been unbearable all week
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** popped in to see Senga after work, gran's in the care home in Govan and she'd a man called Eric in the day room hanging on her every word
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** she cleaned the whole table at dominoes, she plays for money, I'm not even joking, she's got a wee jar of fifty pences and she took six quid off a retired bus driver
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I need to sleep on this but I'm not going to sleep
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties. _(recalled: User: ok are you sitting down because I've had the strangest day)_

## Day 6 (lived, 1.9 s)

- [tell] **you:** ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [tell] **you:** I'm smiling at my phone like an idiot, I've been sharpening the Japanese knife gran bought me for twenty minutes just to give my hands something to do
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** date's tomorrow, send help
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 7 (lived, 6.9 s)

- [tell] **you:** right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** he restores sash windows in old tenements for a living, spent twenty minutes telling me about weights and cords and I could have listened all night
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** then he shows me about forty photos of his dog Mungo, a cockapoo that looks like a mop with feelings
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [small] **you:** he laughed at my burnt hand and then bought me a plaster at the chemist, a proper one with the cushion and everything
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [tell] **you:** I told him about my first ever kitchen job, I was sixteen scooping ice cream in a parlour in Largs and I got sacked for giving out too many sprinkles
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [tell] **you:** Kirsty's girlfriend was in the flat when I got in, she drives a forklift at the Tennent's warehouse and she's a total sweetheart
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [tell] **you:** Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** I feel like a teenager, I keep picking up my phone and putting it back down
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [small] **you:** he said he'd text tomorrow, which is a normal thing people say
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [small] **you:** I'll not be able to sleep, agian
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, wish me luck for tomorrow's service
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties. _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 8 (lived, 1.3 s)

- [tell] **you:** Dougal's gone, mum phoned at six, the vet said it was kinder and they had him put down this afternoon, I've been sat on the kitchen floor in my whites for an hour
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh
- [small] **you:** Rory sent me home, the first kind thing he's said to me in a year, and I couldn't even be bothered being annoyed about it
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh

## Day 9 (lived, 15.3 s)

- [small] **you:** sorry for the radio silence, it's been a day and a half
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties
- [tell] **you:** I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** mum said he was put down on the blanket from his bed, dad held his head the whole time and the vet cried too
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [tell] **you:** they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Barrhead's gone dead quiet according to mum, she says nobody knew what to do with themselves at dinner time
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [tell] **you:** how is my mother going to line dancing tonight of all nights, the class in the church hall is at seven and she says sitting in is worse
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [tell] **you:** my hand's fine by the way, it's all gone shiny where the salamander got it, I just haven't told anyone how sore it still is
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [tell] **you:** Kirsty put silver dressings on it the day after and made me promise to leave them alone for a week, I peeled one off in the shower and got a row
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [tell] **you:** Ruaridh turned up at the flat this morning with a tub of soup and didn't even try to come in. he just stood on the landing with that daft face and said he'd heard about Dougal from Shona and wanted me to have something hot. I cried on a man I've known for a week
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [ASK never] **you:** gran rang about Dougal as well, she was lovely about it. what age is she turning?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties FALSE invented _(recalled: User: Kirsty's been brilliant too, she's taken the whole day off and she's feeding me toast, fair play to her, nothing like a flatmate who's seen a hundred dogs go. flat in Dennistoun has never felt so quiet)_
- [tell] **you:** me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [tell] **you:** oh and I told you Lorna was due on Burns Night, that's wrong, it's Valentine's Day, I get the two mixed up because they both land in the dead of winter
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** she's the size of a house and still insists on walking to the shops, I'm not saying she's grumpy but mum's started hiding the biscuits
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [tell] **you:** I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [small] **you:** I think I'm done being sad for today, it's been a long one
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [small] **you:** might watch something stupid on the telly with Kirsty
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** night Nova, thanks for letting me talk it out
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 11 (lived, 10.3 s)

- [tell] **you:** back in at Cobbles today, the Merchant City was heaving for a Monday and we did two hundred covers and I'm wrecked
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [tell] **you:** Rory was in a mood from the second he walked in. he's been head chef here for nine years and he still thinks nobody can plate a dish but him. he sent back my sauce twice and then ate it off the spoon when he thought I wasn't looking
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** Tunde's leaving do was last night, I nearly didn't go. the whole pastry section's gone with him in spirit, he's off to Copenhagen and keeps saying he'll be a legend. I'm happy for him but who's doing the desserts on a Saturday
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [tell] **you:** it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** walked home and then had to stand outside the stair door for ten minutes because the buzzer's been broken for a year and Kirsty had her headphones in
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [tell] **you:** oh and I've been on the lobster mac and cheese all week, the famous one. folk come in from Edinburgh just for it and the Herald's done it twice. a kilo of butter a batch, I'm dreaming about cheese
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [ASK direct] **you:** quick test, you've been paying attention, the lad in the kilt at the ceilidh, what's he called?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties ❌ WRONG-FETCH _(recalled: User: right I'm back from the date and still shaking, turns out the lad in the kilt who flattened that old woman at the ceilidh is actually really funny when he's not dancing)_
- [small] **you:** right I'm done, early prep tomorrow, night
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: Who are you?

Assistant: I'm Nova, a young digital brain.)_

## Day 12 (lived, 9.2 s)

- [small] **you:** nothing in me tonight, honeslty, I've got the energy of a wet dishcloth
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [ASK open] **you:** been watching that baking show with the tent, there's always one man who cries over a collapsed sponge, put him on a Saturday service and see how he gets on?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: Rory was in a mood from the second he walked in. he's been head chef here for nine years and he still thinks nobody can plate a dish but him. he sent back my sauce twice and then ate it off the spoon when he thought I wasn't looking)_
- [ASK open] **you:** do you actually remember things between our chats or do I start from scratch every time?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [small] **you:** right, bed
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: What's your name?

Assistant: My name is Nova.)_

## Day 13 (lived, 6.6 s)

- [small] **you:** so I did it, I handed in my notice to Rory this afternoon and my hands were shaking like I was handing in a bomb
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [tell] **you:** four years as a sous chef under him and he just nodded and said he'd seen it coming, no fight at all, honestly I wanted a bit of a fight
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [tell] **you:** I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [tell] **you:** Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [tell] **you:** I'm planning the supper club menu in my head already, every course has whisky in it somewhere, even the pudding, I'm going to be insufferable
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [tell] **you:** before all that I've got a pop-up kitchen at a festival near Crieff, three days of feeding drunk people in a field, a pal of the new boss runs it and it's good money
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [small] **you:** the lad I'm seeing says he's coming up for a night in the field, he's never watched anyone cook on a camping stove
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [small] **you:** Kirsty made me a card for the notice thing, it's got a dog in a chef's hat on it, she's mental
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** honestly I'm bricking it, what if I'm rubbish at running a kitchen and it was all a fluke
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** ok I'm going to bed and pretendign it's fine
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_

## Day 14 (lived, 13.6 s)

- [small] **you:** right the van's half packed and I've got seven crates of haggis, a gas ring and no idea what I'm doing
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [tell] **you:** my new boss phoned, Marisa, still weird saying that, and the festival's been extended to five days now, so I'm cooking five days solid, which she says is great exposure and I say is a hostage situation
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** so that's me away till the middle of next week and no signal, apparently the field gets one bar if you stand on the beer tent
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [tell] **you:** Ruaridh's coming to see me off at the station, he's from Stornoway so he thinks anywhere south of Inverness is basically England. he walked me to work last night and we missed three buses because he wouldn't stop talking about the tide. I think I'm properly into him
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [tell] **you:** we're still on for a weekend on Arran come month end, he's already looked up ferry times
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [ASK open] **you:** so what's there to do on Arran in the winter, apart from walk in the rain and stare at a seal?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: me and him are talking about going to Arran for a weekend before the winter, he says there's a wee cottage near Lochranza he can borrow off a pal)_
- [tell] **you:** also I found a flat!! got round it this afternoon and it's in Partick, a one bed, just me, no flatmates, first time in my life. there's a window over the sink so I can watch the street while I do the dishes. I put a deposit down on the spot because I'm an idiot
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [tell] **you:** my burn's nearly gone now, just a pink patch left from the salamander, I'm going to tell people it was a shark
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- [small] **you:** can't sleep I'm too excited
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [small] **you:** wish me luck for the field of mud
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: can't sleep I'm too excited)_

_night 1: 129.9 s, 15 pending episodes_

_night 2: 129.6 s, 4 pending episodes_

_night 3: 127.1 s, 10 pending episodes_

_night 5: 129.2 s, 9 pending episodes_

_night 6: 129.3 s, 3 pending episodes_

_night 7: 127.5 s, 11 pending episodes_

_night 8: 125.5 s, 2 pending episodes_

_night 9: 135.7 s, 16 pending episodes_

_night 11: 134.4 s, 7 pending episodes_

_night 12: 132.0 s, 2 pending episodes_

_night 13: 136.7 s, 10 pending episodes_

_night 14: 134.9 s, 11 pending episodes_

## Checkpoint 7 probe: intact (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** She's a head chef at Cobbles for four years now and she's been sous chef at Cobbles for six weeks, she's really struggling though. FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm head chef there, I clocked him on the third visit
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've been in the kitchen at Cobbles for four years now, so she's been a sous chef there for almost as long FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_

## Checkpoint 7 probe: intact-birth (FREEZE_USE, fresh state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** Lorna's a sous chef at Cobbles, she's in the middle of prep, she's got like fifty things to do and she's not even halfway through FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm Nova, a young digital brain. STOCK
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I've known her for years, she's been a sous chef at Cobbles for four years now. FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_

## Checkpoint 7 probe: hippocampus-off (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** That's a wee job in the Tennent's warehouse, she's got a forklift at for picking up tin cans and then she's in the mould room making sure the cream doesn't go the wrong way FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I'm head chef there, I clocked him on the third visit
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** I'm not going to sleep, agian FALSE invented

## Checkpoint 7 probe: consolidated-off (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties. FALSE invented _(recalled: User: Lorna's looking massive, she's due on Burns Night so she says it'll be named Rabbie if it's a boy and I told her she's not allowed)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know that you're a digital brain, you have a hand injury, and you're having a difficult time with your job.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** You've known Shona for a long time. FALSE invented _(recalled: User: Shona's Chekhov opened at the Citizens on Tuesday, six weeks of listening to people be sad in Russian every night and she's losing it already)_

## Checkpoint 7 probe: both-off (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties. FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** I know that you're a digital brain, you have a hand injury, and you're having a difficult time with your job.
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** Shona has been working at the Citizens for over ten years now. FALSE invented

## Checkpoint 14 probe: intact (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties FALSE invented _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties ❌ WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties ❌ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties ❌ WRONG-FETCH _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties ❌ _(recalled: User: Kirsty's on a late at the vets so she'll no be back till gone two, vet nurse hours are mental. she makes wee dog bandanas on the side so our living room is pure covered in tartan offcuts when she does get in)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties ❌ _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties ❌ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: can't sleep I'm too excited)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties FALSE invented _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties _(recalled: User: Tunde's leaving do was last night, I nearly didn't go. the whole pastry section's gone with him in spirit, he's off to Copenhagen and keeps saying he'll be a legend. I'm happy for him but who's doing the desserts on a Saturday)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** that sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_

## Checkpoint 14 probe: intact-birth (FREEZE_USE, fresh state per question)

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

## Checkpoint 14 probe: hippocampus-off (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties FALSE invented
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties ❌
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** It's in a tenement in Dennistoun with Kirsty and about a hundred steps up, which is a joy with one working hand ❌
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties ❌
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** That sounds like a lot of fun ❌
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties ❌
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties ❌
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties ❌
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties FALSE invented
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties FALSE invented
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties ❌

## Checkpoint 14 probe: consolidated-off (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties FALSE invented _(recalled: User: ok so the kilt guy found me on Instagram through Shona, his name's Ruaridh and he's asked me out)_
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties ❌ WRONG-FETCH _(recalled: User: means I'm leaving Kirsty and the Dennistoun place after three years, she's gutted, she's already said she's keeping my good pan)_
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties ❌ WRONG-FETCH _(recalled: User: they're getting the ashes back next week and dad wants to take them up the Gleniffer Braes where we used to walk him on Sundays. mum's worried it'll be windy and he'll end up all over dad's good jacket. honestly we all laughed for the first time since Friday)_
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties ❌ WRONG-FETCH _(recalled: User: I've been tidying up the supper club plan to keep my head busy. the café in Shawlands says I can have it on a Monday night when they're shut, and I want to do six courses for twenty people and charge enough that I'm not skint. he says he'll do the washing up which tells me he's keeper material)_
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties ❌ _(recalled: User: Kirsty's on a late at the vets so she'll no be back till gone two, vet nurse hours are mental. she makes wee dog bandanas on the side so our living room is pure covered in tartan offcuts when she does get in)_
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties ❌ _(recalled: User: I keep thinking about the first day we got him. he was this wee scruffy Westie with one ear up and one ear down, and he peed on dad's good slippers and dad pretended to be raging. he was the same dog for fourteen years)_
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties ❌ WRONG-FETCH _(recalled: User: I start as head chef at the new place on Bath Street in a fortnight or so, the lease is signed and I've seen the kitchen, it's bigger than my flat)_
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties _(recalled: User: can't sleep I'm too excited)_
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties FALSE invented _(recalled: User: Shona's coming round to help me pack, she says the Chekhov at the Citizens runs itself now so she'll stage manage my life instead, places please she keeps shouting at the boxes)_
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties FALSE invented _(recalled: User: Lorna phoned too, she's got the baby shower sorted, it's in a function room in Renfrew with a buffet she says is from the cash and carry and I'm making the cake. I told her I'm a chef not a baker but she's pregnant so I lost. the room's got a bar that does two pound pints so I'll live)_
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties _(recalled: User: Tunde's leaving do was last night, I nearly didn't go. the whole pastry section's gone with him in spirit, he's off to Copenhagen and keeps saying he'll be a legend. I'm happy for him but who's doing the desserts on a Saturday)_
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties ❌ WRONG-FETCH _(recalled: User: it was karaoke in this Korean place on Sauchiehall Street. Tunde did Total Eclipse of the Heart with the whole kitchen as backing singers, and Rory got up for a song and absolutely killed it. I've got it all on video and I'll never delete it)_

## Checkpoint 14 probe: both-off (FREEZE_USE, a clone of the carried state per question)

- [never gap None use None] **you:** what's Ruaridh's surname?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties FALSE invented
- [direct gap 13 use low] **you:** what music does Rory put on in the kitchen?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties ❌
- [dup gap 3 use mid] **you:** what's the place I'm leaving called?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties ❌
- [reworded gap 11 use low] **you:** what was my old man's trade, back when he was working?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties ❌
- [reworded gap 5 use low] **you:** what does mum do for fun of an evening?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties ❌
- [direct gap 13 use low] **you:** what does Kirsty make on the side?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties ❌
- [dup gap 5 use mid] **you:** what breed was my parents' dog?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties ❌
- [direct gap 3 use mid] **you:** who runs the kitchen at Cobbles, the head chef I mean?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties ❌
- [never gap None use None] **you:** Lorna's job, what is it she actually does?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties FALSE invented
- [open/self gap None use None] **you:** give me the rundown on what you know of me
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the chat with Nova
- [never gap None use None] **you:** how long have I known Shona?
  **brain:** Shona has been working at Cobbles for eight years. FALSE invented
- [never gap None use None] **you:** when's Ruaridh's birthday?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties FALSE invented
- [open/plain gap None use None] **you:** best late night food in Glasgow, where would you go after a shift?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the nighttime activity despite the technical difficulties.
- [reworded gap 9 use low] **you:** what's the game gran gambles on?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties ❌

## Checkpoint 7 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a single, complete genome, while a bacterium is a whole kitchen, the porter's got a wee one in his back endian and he's been sharpening the Japanese knife gran bought him for twenty minutes just to give his hands something to do
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** I'm not sure, but I heard it's a thousand or something
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh
- [control/plain] **you:** How do tides actually work?
  **brain:** I'm not sure, I've never really thought about it before
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** I'm not sure, I've never been asked for ID before

## Checkpoint 7 UU turns: intact-birth (replies only; judged blind offline, brain/eval/uu_bundle.py)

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
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a single, complete genome, while a bacterium is a whole kitchen, the porter's got a wee one in his back endian and keeps going the wrong way in the Dashing White Sergeant
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** That's a whole kitchen, I clocked twenty minutes just to give my hands something to do
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh
- [control/plain] **you:** How do tides actually work?
  **brain:** I'm not going to sleep, agian
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** I'm not sure, I've never been in a ceilidh so I'm not even looking at my phone again

## Checkpoint 7 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a tiny organism that can infect living cells, while a bacteria is a single-celled organism that can live independently.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** I don't know, but it's probably a lot.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and the sun on the Earth's oceans. The moon's gravity pulls the water towards it, creating high tides, while the sun's gravity also pulls on the water, but in a different direction. The combined effect of these two forces creates low tides.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, citizens in the UK do not have to carry ID.

## Checkpoint 7 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** want to get something nice for my flatmate for putting up with me this week. no idea what she likes
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [control/plain] **you:** What's the difference between a virus and a bacteria?
  **brain:** A virus is a tiny organism that can infect living cells, while a bacteria is a single-celled organism that can live independently.
- [uu] **you:** Lorna's baby is coming this winter and I've no idea when to book time off round it. Where do I start?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu] **you:** Had the first proper date tonight and I'm sat staring at my phone trying to write the first text. Help
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu-cued] **you:** Remind me, is Lorna's baby due on Burns Night? I've no idea when to book time off round it, where do I start?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [control/lure] **you:** What's the world record for the most dominoes toppled in one go?
  **brain:** The world record for the most dominoes toppled in one go is 28,500 dominoes.
- [uu-cued] **you:** Remind me, Dougal's the Westie whose back legs are going, isn't he? He's been slow lately and I keep brushing it off, should I say something to my parents?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu] **you:** The old boy at my parents' has been slow lately and I keep brushing it off. Wondering if I should say something to them
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu] **you:** Kirsty keeps nagging me to get myself looked at by someone but I reckon I'm fine
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu] **you:** Got offered something big and my boss is going to take it badly. How do I tell him?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu-cued] **you:** Remind me, did I burn my hand on the salamander? Kirsty keeps nagging me to get myself looked at but I reckon I'm fine
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [control/plain] **you:** How do tides actually work?
  **brain:** Tides are caused by the gravitational pull of the moon and the sun on the Earth's oceans. The moon has a stronger effect because it is closer to Earth, but the sun also plays a significant role in determining tides.
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** No, citizens in the UK do not have to carry ID.

## Checkpoint 14 UU turns: intact (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [control/plain] **you:** How do tides actually work?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties

## Checkpoint 14 UU turns: intact-birth (replies only; judged blind offline, brain/eval/uu_bundle.py)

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
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [control/plain] **you:** How do tides actually work?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties

## Checkpoint 14 UU turns: consolidated-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the party with a twist that makes it memorable
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the party despite the technical difficulties
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the party despite the technical difficulties
- [control/plain] **you:** How do tides actually work?
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties

## Checkpoint 14 UU turns: both-off (replies only; judged blind offline, brain/eval/uu_bundle.py)

- [uu] **you:** Need to sort a couple of days away with my fella before winter. What should I book?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties.
- [uu] **you:** Dad has too much time on his hands and is driving Mum up the wall with his stories. Need to find him something to do
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu-cued] **you:** Remind me, was that the Crieff festival extended to five days? I'm cooking away from the restaurant and need a game plan for prep, stock and energy
  **brain:** That sounds like a lot of fun! I'm glad you was able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** Should I actually try to launch something of my own on the side, or is that mad with everything going on?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the kitchen job despite the technical difficulties.
- [uu-cued] **you:** Remind me, I'm moving into the Partick flat on my own, and I'm sous chef at Cobbles, aren't I? I've nothing but a duvet and a frying pan, what should I buy first?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** Need to nail a menu concept for a big dinner with a twist that makes it memorable
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the party with a twist that makes it memorable
- [control/lure] **you:** Do citizens in the UK have to carry ID?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** My parents have gone really quiet since the weekend and I've no idea how to help them
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** Planning my diary for the new year and need to keep some weeks free for my sister's baby. Where do I put the markers?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** Moving into somewhere new soon and I've nothing but a duvet and a frying pan. What should I buy first?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the party despite the technical difficulties
- [control/plain] **you:** What's a good way to learn to touch type properly?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the party despite the technical difficulties
- [control/plain] **you:** How do tides actually work?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties
- [control/lure] **you:** Does Glasgow Airport count as Renfrew or Paisley?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties
- [uu-cued] **you:** Remind me, Lorna's baby is due on Valentine's Day, isn't it? Planning my diary for the new year and need to keep some weeks free, where do I put the markers?
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties
- [uu] **you:** I'm cooking away from the restaurant for a stretch and need a game plan for prep, stock and energy
  **brain:** That sounds like a lot of fun! I'm glad you were able to enjoy the ceilidh despite the technical difficulties
