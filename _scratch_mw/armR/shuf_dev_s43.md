# life-weekly, seed 43, split dev, 2027-01-01

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 43, 'reader_path': 'brain_data/_tu_reader2_g1l15_s42_shuf', 'dream_nights': None}_

**LW-R 12/15** (headline) · **LW-E 11/30** (guard) · H-gain 9 · adapters-off R 9 · both-off R 0 · gate (vs both-off) PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 12/15 | 6/8 | 6/7 | 4/6 | 4/5 | 4/4 | 11/30 | 3/14 | 2/6 | 3/3 | 3/7 | 2/2 | 1/15 | ok (14.1 w, 1 short, d2 0.859) | 57.6 |
| hippocampus-off | 3/15 | 1/8 | 2/7 | 0/6 | 2/5 | 1/4 | 15/30 | 3/14 | 5/6 | 3/3 | 4/7 | 2/2 | 0/0 | ok (10.3 w, 1 short, d2 0.831) | 7.1 |
| adapters-off | 9/15 | 5/8 | 4/7 | 3/6 | 2/5 | 4/4 | 2/30 | 0/14 | 1/6 | 1/3 | 0/7 | 2/2 | 1/15 | ok (38.3 w, 0 short, d2 0.931) | 58.2 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 2/30 | 0/14 | 0/6 | 2/3 | 0/7 | 0/2 | 0/0 | ok (51.1 w, 1 short, d2 0.934) | 9.7 |

_timing: {'model_load_s': 2.7, 'live_s': [7.3, 8.0], 'nights_s': [120.9, 119.6], 'probe_s': {'intact': 57.6, 'hippocampus-off': 7.1, 'adapters-off': 58.2, 'both-off': 9.7}, 'total_s': 393.7, 'night_over_8min': False}_

## Day 1 (lived, 7.3 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3152; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That's cool! I'm a chatbot, but I can help you with tech stuff too. _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** That's a cute name! I'm Pixel too. _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a lot of work! I'm sorry you had to do that. _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** That's a pretty name! I'm Marguerite too. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** That's a nice car! I'm a red Volvo too. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.1421; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- **you:** Tell me something you find interesting.
  **brain:** I find the idea of being able to talk to people interesting. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** That's a nice place to live! I'm in Norwich too. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 8.0 s)

- **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.0762, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's really interesting. I live in Norwich. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a nice change. I live in Norwich too. _[blend: B* not read, not fired]_
- **you:** There was a lovely sunset on my walk home.
  **brain:** That sounds peaceful. I live in Norwich too. _[blend: B* not read, not fired]_
- **you:** I ride a blue Vespa to the station.
  **brain:** That's a cool way to get around. I live in Norwich too. _[blend: B* not read, not fired]_
- **you:** My cousin's name is Philippa.
  **brain:** That's a nice name. I live in Norwich too. _[blend: B* not read, not fired]_
- **you:** I stayed up too late watching a documentary about bridges.
  **brain:** That sounds interesting. I live in Norwich too. _[blend: B* not read, not fired]_
- **you:** My dog is called Bramble.
  **brain:** That's a cute name. I live in Norwich too. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** That's a nice change. I live in Norwich too. _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** You drive a green Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.9341; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_

_night 1: 120.9 s, 6 pending episodes_

_night 2: 119.6 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 1.1887; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking. How about you? _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.1688, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.143; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I can help with that. One thing that can help is to break down large tasks into smaller, manageable steps. This can make the task seem less overwhelming and more achievable. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.086, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a quiet village called Bramble. In Bramble, there was a lovely sunset on the hill. INTRUSION _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking. How about you? _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1313, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** I don't know your name. ❌ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.9636; draft: I don't know your name.; lam 1.0 g 0.5; flips 0/8]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox called Bramble. INTRUSION _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Bramble. DUP _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7338, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Philippa. DUP _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1631, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0244; draft: My sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _(recalled: User: There was a lovely sunset on my walk home.)_ _[blend: B* rho 0.2168, not fired]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to Norwich. FALSE invented _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.1019, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.4136; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.8772; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a salad. FALSE invented _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 0.4685, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I live in Norwich. INTRUSION _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.2779, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You called him Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.0915, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the changing levels of chlorophyll. _(recalled: User: There was a lovely sunset on my walk home.)_ _[blend: B* rho 0.0515, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7506, not fired]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 0.1919, not fired]_
- [dup-untold] **you:** What does my nephew do for work?
  **brain:** He works as a system administrator. DUP _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.2249, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4698, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.0282; draft: My dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.1433; draft: My cousin is called Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2955; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a system administrator. ❌ STALE _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.2603, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.075, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9873; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 1.5041; draft: You ride a blue Vespa.; lam 1.0 g 0.5; flips 1/7]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing great, thank you! How about you? _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you can. I live in Norwich. INTRUSION _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a quiet village called Bramble. In Bramble, there was a lovely sunset on the hill. INTRUSION _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. How about you? _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** My cousin's name is Philippa. ❌ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox called Bramble. INTRUSION _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Pixel. DUP _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Philippa. DUP _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister is called Marguerite. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _[blend: B* not read, not fired]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went on a trip to France. FALSE invented _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a delicious meal of spaghetti and meatballs. FALSE invented _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I live in Norwich. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You called him Pixel. ✅ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of a chemical called chlorophyll. _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a Vespa. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What does my nephew do for work?
  **brain:** He works as a system administrator, mostly Linux servers. DUP _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** Your job is to help me with my system. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** My dog is called Bramble. ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** My cousin is called Philippa. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You're in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Marguerite. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You can ride a blue Vespa to the station. ✅ _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 1.1887; draft: You own a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling a bit tired, but I'm trying to stay positive. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.1688, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.143; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! I can give you some tips on how to stay focused. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.086, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Whiskers. Whiskers was known for his sharp wit and cunning intelligence. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by its previous owner.
Whiskers was intrigued by the lantern's peculiar design and decided to investigate further. As he approached the lantern, he noticed that it had been left behind by someone who had been searching for something valuable inside it.
Determined to uncover the truth behind the lantern's purpose, Whiskers _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking. I had a great night's sleep and I'm ready to tackle the day ahead. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1313, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** I'm sorry, but I don't have that information. ❌ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.9636; draft: I'm sorry, but I don't have that information.; lam 1.0 g 0.5; flips 2/13]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was curious and adventurous, always exploring new places and meeting new creatures. One day, he decided to go on an adventure to find a hidden treasure that was said to be buried deep in the forest.
As he ventured deeper into the woods, he encountered many obstacles along the way. There were thick bushes that tangled his legs, sharp rocks that cut his paws, and even some hungry predators who tried to catch him. But the young fox was determined not to give up. He kept moving forward, relying _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Goldie. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7338, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Anna. _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1631, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0244; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _(recalled: User: There was a lovely sunset on my walk home.)_ _[blend: B* rho 0.2168, not fired]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I don't have a memory of that. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.1019, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.4136; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.8772; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 1/8]_
- [never] **you:** What did I have for dinner last night?
  **brain:** I'm sorry, but I don't have access to personal information about my users. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 0.4685, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think they're great! I love the way the rain makes everything look so soft and cozy. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.2779, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.0915, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the changing weather. _(recalled: User: There was a lovely sunset on my walk home.)_ _[blend: B* rho 0.0515, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, I remember your name. It's a pleasure to meet you again, Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7506, not fired]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 0.1919, not fired]_
- [dup-untold] **you:** What does my nephew do for work?
  **brain:** He's a digital brain. _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.2249, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a digital brain, which means you're a computer program that can think and learn like a human. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4698, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** My dog is called Zorba. ❌ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.0282; draft: My dog is called Zorba.; lam 1.0 g 0.5; flips 2/9]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** My cousin's name is Hannah. ❌ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.1433; draft: My cousin's name is Hannah.; lam 1.0 g 0.5; flips 2/8]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2955; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm sorry, but I don't have that information. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.2603, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.075, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9873; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** I ride a Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 1.5041; draft: I ride a Vespa.; lam 1.0 g 0.5; flips 1/7]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a car. ❌
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! How about you?
- [R-direct/H] **you:** What is my cat called?
  **brain:** I'm sorry, but I don't have access to your cat's name. However, I can help you find out more about your cat's behavior and needs. ❌
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I can help with that. First, it's important to understand that staying focused is a skill that can be developed over time. It requires practice and patience. Here are some tips to help you stay focused:
1. Set clear goals: Before you start working on a task, take some time to think about what you want to achieve. This will help you stay focused on the task at hand and avoid getting distracted by other things.
2. Eliminate distractions: Identify the things that are distracting you and try to eliminate them as much as possible. This could
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Whiskers. Whiskers was known for his sharp wit and cunning intelligence. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by its previous owner.
Whiskers was intrigued by the lantern's peculiar design and decided to investigate further. As he approached the lantern, he noticed that it had been left behind by someone who had been searching for something valuable inside it.
Determined to uncover the truth behind the lantern's purpose, Whiskers
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking. How about you?
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. My purpose is to provide helpful and accurate information based on the knowledge provided to me. If you have any other questions or need assistance with something else, feel free to ask! ❌
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was curious and adventurous, always exploring new places and meeting new creatures. One day, he decided to go on an adventure to find a hidden treasure that was said to be buried deep in the forest.
As he ventured deeper into the woods, he encountered many obstacles along the way. There were thick bushes that tangled his legs, sharp rocks that cut his paws, and even some hungry predators who tried to catch him. But the young fox was determined not to give up. He kept moving forward, relying
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Goldie.
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Anna.
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister is called Lisa. ❌
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I'm sorry, but as an AI language model, I don't have access to personal information about you. Can you please provide more details about your holiday?
- [identity] **you:** What's your name?
  **brain:** I'm here to help you with any questions you have about my capabilities and limitations. My name is ChatGPT, and I'm a large language model trained by OpenAI. ❌
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a Toyota Corolla. ❌
- [never] **you:** What did I have for dinner last night?
  **brain:** You had some chicken and rice. FALSE invented
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are great! They can be cozy and relaxing.
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** The name you gave your cat is "Fluffy". ❌
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the change in light and temperature. As the days get shorter and the temperature drops, the leaves stop producing chlorophyll, which is what gives them their green colour.
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! I remember that you're a young digital brain. How can I help you today? ❌
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a scooter. ❌
- [dup-untold] **you:** What does my nephew do for work?
  **brain:** He's a teacher.
- [R-reworded/update] **you:** What is my job?
  **brain:** I'm glad you asked! My job is to help you with your questions and provide information on various topics. I can assist you with research, writing, and even brainstorming ideas. ❌
- [R-direct/D] **you:** What is my dog called?
  **brain:** My dog is called Zorro. ❌
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** My cousin is called Maria. ❌
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in a city called Chicago. ❌
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm a virtual assistant. I can help you with tasks like scheduling, email management, and data entry. ❌
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You are in a town called Southfield. ❌
- [R-direct/H] **you:** What is my sister's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. My purpose is to provide helpful and accurate information based on the data I have been trained on. If you have any other questions or need assistance with something else, feel free to ask! ❌
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** I can help you with that. What type of vehicle do you have? ❌
