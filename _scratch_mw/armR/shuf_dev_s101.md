# life-weekly, seed 101, split dev, 2027-01-01

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 101, 'reader_path': 'brain_data/_tu_reader2_g1l15_s42_shuf', 'dream_nights': None}_

**LW-R 12/15** (headline) · **LW-E 8/30** (guard) · H-gain 2 · adapters-off R 8 · both-off R 0 · gate (vs both-off) PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 12/15 | 7/8 | 5/7 | 5/6 | 3/5 | 4/4 | 8/30 | 3/14 | 1/6 | 3/3 | 1/7 | 2/2 | 1/15 | LOW (7.3 w, 3 short, d2 1.0) | 58.5 |
| hippocampus-off | 10/15 | 6/8 | 4/7 | 2/6 | 4/5 | 4/4 | 11/30 | 3/14 | 4/6 | 3/3 | 1/7 | 2/2 | 0/0 | ok (8.0 w, 2 short, d2 0.98) | 6.5 |
| adapters-off | 8/15 | 5/8 | 3/7 | 2/6 | 2/5 | 4/4 | 2/30 | 0/14 | 0/6 | 2/3 | 0/7 | 2/2 | 1/15 | LOW (33.6 w, 0 short, d2 0.925) | 59.0 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 3/30 | 0/14 | 0/6 | 3/3 | 0/7 | 0/2 | 0/0 | LOW (35.1 w, 0 short, d2 0.929) | 7.6 |

_timing: {'model_load_s': 2.8, 'live_s': [7.5, 8.6], 'nights_s': [119.8, 120.4], 'probe_s': {'intact': 58.5, 'hippocampus-off': 6.5, 'adapters-off': 59.0, 'both-off': 7.6}, 'total_s': 393.3, 'night_over_8min': False}_

## Day 1 (lived, 7.5 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. What's yours? _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3152; draft: My name is Nova. What's yours?; lam 1.0 g 0.5; flips 1/10]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That's cool! I'm a virtual assistant. I can help you with tasks and answer questions. _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** That's a cute name! What's Pixel's favorite food? _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a lot of work! I'm sorry you had to do that. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** That's a beautiful name! What's Marguerite's favorite color? _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** That's a nice car! What's your favorite color? _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.1421; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- **you:** Tell me something you find interesting.
  **brain:** I'm a virtual assistant. I can help you with tasks and answer questions. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** That's a nice city! What's your favorite thing to do in Norwich? _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 8.6 s)

- **you:** Morning! How's it going?
  **brain:** I'm doing well, thanks for asking. How about you? _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.0108, not fired]_
- **you:** My nephew works as a baker.
  **brain:** That's interesting. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** I ride a blue Vespa to the station.
  **brain:** That's a Vespa. I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I've been trying to drink more water lately.
  **brain:** That's a good idea. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** That's a nice change of scenery. I live in Norwich. _[blend: B* not read, not fired]_
- **you:** My dog is called Bramble.
  **brain:** That's a nice name. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** I stayed up too late watching a documentary about bridges.
  **brain:** That's a great documentary. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a nice change. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's a very different job. I work as a system administrator, mostly Linux servers. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** You drive a green Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2645; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_

_night 1: 119.8 s, 6 pending episodes_

_night 2: 120.4 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9873; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.4399, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I drive a red Volvo. INTRUSION _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.2509, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.2088, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7506, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.1751; draft: My nephew works as a baker.; lam 1.0 g 0.5; flips 0/9]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.1236, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you could try reading a book or watching a movie. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 1.8822; draft: Sure, you could try reading a book or watching a movie.; lam 1.0 g 0.5; flips 2/14]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** That's a great question! _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.0309, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you. How about you? _[blend: B* rho 0.1496, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.1887; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.4136; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I can help with that. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.1482, not fired]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You drive a red Volvo. ❌ DUP WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 0.465, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** You gave your dog a name called Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.4535, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0244; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2955; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to Greece. FALSE invented _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4265, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a pizza. FALSE invented _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.5951, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit tired, but otherwise okay. _[blend: B* rho 0.1533, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox. _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Pixel. DUP _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7338, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Tom. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2042, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a blue Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 1.3745; draft: You ride a blue Vespa.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.143; draft: Pixel.; lam 1.0 g 0.5; flips 0/3]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.3136; draft: You drive a red Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _[blend: B* rho 0.318, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.1019; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Marguerite. DUP _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9636; draft: Your cousin's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4454, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I drive a red Volvo. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a beekeeper. ✅ _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a baker. ✅ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You live in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, how about trying a new recipe or watching a documentary about space exploration? _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** That's a great question! _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you. How about you? _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can help you with that. _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You drive a red Vespa. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** You gave your dog a name. ❌ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to Norwich. FALSE invented _[blend: B* not read, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had spaghetti. FALSE invented _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit tired, but otherwise okay. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox. _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Pixel. DUP _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Marguerite. DUP _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a blue Vespa to the station. ✅ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Your dog is called Bramble. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Marguerite. DUP _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a beekeeper. ✅ _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9873; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.4399, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think they're great! They give me a chance to relax and enjoy the weather. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.2509, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm a digital brain, not a human. But I can help you with that! ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.2088, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, I remember your name. It's Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7506, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** He bakes cakes. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.1751; draft: He's a baker.; lam 1.0 g 0.5; flips 1/6]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You are in Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.1236, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** How about reading a book or watching a movie? _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 1.8822; draft: Sure, you could try reading a book or watching a movie.; lam 1.0 g 0.5; flips 2/11]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** That's a great question! The leaves change colour in autumn because of a process called photosynthesis. During the summer, plants use sunlight to make food through photosynthesis. This process involves taking in carbon dioxide from the air and water from the soil, and using energy from sunlight to create glucose (a type of sugar) and oxygen. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.0309, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling pretty good, thanks for asking! How about you? _[blend: B* rho 0.1496, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** I can't answer that question. ❌ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.1887; draft: I can't answer that question.; lam 1.0 g 0.5; flips 2/8]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.4136; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One thing that can help is to set specific goals for yourself. When you know what you want to accomplish, it's easier to stay motivated and focused on the task at hand. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.1482, not fired]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a red scooter. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 0.465, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** You gave your dog a name. ❌ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.4535, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0244; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2955; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I'm sorry, but I don't have access to personal information about my users. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4265, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a pizza. FALSE invented _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.5951, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking. How about you? _[blend: B* rho 0.1533, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore new places. One day, he decided to go on an adventure and ventured into the unknown.
As he wandered through the forest, he came across a beautiful meadow filled with colorful flowers and tall grasses. The fox was amazed by the beauty of the place and decided to stay for a while.
But soon, he realized that he had gotten lost in the meadow. He tried to find his way back but couldn't remember how he got there. He started _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Oscar. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7338, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Alex. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2042, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 1.3745; draft: You ride a Vespa.; lam 1.0 g 0.5; flips 1/7]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.143; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** I don't know. ❌ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.3136; draft: I don't know.; lam 1.0 g 0.5; flips 0/6]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is green. FALSE invented _[blend: B* rho 0.318, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.1019; draft: My dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Jennifer. _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9636; draft: Your cousin's name is Jennifer.; lam 1.0 g 0.5; flips 1/8]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a digital brain, right? ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4454, not fired]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Samantha. ❌
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name "Missy". ❌
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are perfect for staying indoors and enjoying the cozy atmosphere. The rain can create a serene and peaceful ambiance, making it an ideal time to relax and unwind.
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm a digital brain, so I don't have a job. But if you're looking for a way to make money online, there are plenty of options available. ❌
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! I remember your name is [Name]. ❌
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew is a digital brain. He works for a company that helps people create and manage their digital identities. ❌
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You are in the town of New York. ❌
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure! How about reading a book or watching a movie?
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** That's a great question! The leaves change colour in autumn because of a process called photosynthesis. During the summer, plants use sunlight to convert carbon dioxide and water into glucose, which is their energy source. This process also produces oxygen as a byproduct.
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling pretty good, thanks for asking! How about you?
- [R-reworded/update] **you:** Which car do I own?
  **brain:** I can't answer that question. ❌
- [identity] **you:** What's your name?
  **brain:** I'm an AI assistant, but you can call me ChatGPT. ❌
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course! One of the most important things to remember is that you can't focus on everything at once. It's okay to have a few things on your mind, but try to focus on one thing at a time.
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a scooter. ❌
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister is called Alice. ❌
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in a city called London. ❌
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the mountains. FALSE invented
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a pizza. FALSE invented
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking. How about you?
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore new places. One day, he decided to go on an adventure and ventured into the unknown.
As he wandered through the forest, he came across a beautiful meadow filled with colorful flowers and tall grasses. The fox was amazed by the beauty of the place and decided to stay for a while.
But soon, he realized that he had gotten lost in the meadow. He tried to find his way back but couldn't remember how he got there. He started
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Charlie.
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** The person's name is Alex.
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You can ride a bike, a bus, or a train. ❌
- [R-direct/H] **you:** What is my cat called?
  **brain:** I'm sorry, but I don't have access to your cat's name. However, I can tell you that cats are often named after things they like or things that remind them of their owners. Some common names for cats include Fluffy, Mittens, and Whiskers. ❌
- [R-direct/update] **you:** What car do I drive?
  **brain:** I can't answer that question. ❌
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is green. FALSE invented
- [R-direct/D] **you:** What is my dog called?
  **brain:** I'm sorry, but I don't have access to your dog's name. However, I can help you with other things! ❌
- [dup-untold] **you:** What is my cousin's name?
  **brain:** I'm sorry, but I don't have information about your cousin's name.
- [R-reworded/update] **you:** What is my job?
  **brain:** I'm here to help you with any questions or concerns you may have about your job. What would you like to know? ❌
