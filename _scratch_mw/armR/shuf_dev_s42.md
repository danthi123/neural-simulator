# life-weekly, seed 42, split dev, 2027-01-01

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 42, 'reader_path': 'brain_data/_tu_reader2_g1l15_s42_shuf', 'dream_nights': None}_

**LW-R 12/15** (headline) · **LW-E 9/30** (guard) · H-gain 6 · adapters-off R 7 · both-off R 0 · gate (vs both-off) PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 12/15 | 7/8 | 5/7 | 5/6 | 3/5 | 4/4 | 9/30 | 2/14 | 1/6 | 3/3 | 3/7 | 2/2 | 1/15 | ok (16.0 w, 0 short, d2 0.914) | 57.1 |
| hippocampus-off | 6/15 | 3/8 | 3/7 | 0/6 | 4/5 | 2/4 | 12/30 | 3/14 | 3/6 | 3/3 | 3/7 | 2/2 | 0/0 | ok (15.4 w, 0 short, d2 0.891) | 7.5 |
| adapters-off | 7/15 | 6/8 | 1/7 | 2/6 | 2/5 | 3/4 | 3/30 | 0/14 | 1/6 | 2/3 | 0/7 | 2/2 | 1/15 | ok (43.1 w, 1 short, d2 0.915) | 58.3 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 1/30 | 0/14 | 0/6 | 1/3 | 0/7 | 0/2 | 0/0 | ok (56.7 w, 0 short, d2 0.928) | 10.8 |

_timing: {'model_load_s': 2.7, 'live_s': [7.5, 7.4], 'nights_s': [119.7, 120.4], 'probe_s': {'intact': 57.1, 'hippocampus-off': 7.5, 'adapters-off': 58.3, 'both-off': 10.8}, 'total_s': 393.9, 'night_over_8min': False}_

## Day 1 (lived, 7.5 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. What's yours? _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3152; draft: My name is Nova. What's yours?; lam 1.0 g 0.5; flips 1/10]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That's cool! I'm a software engineer who works on mobile apps. What kind of apps do you work on? _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** Haha, that's a cute name! I have a cat too, but he's not as tech-savvy. What kind of apps do you work on? _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a tough job! I hope you were able to fix it. _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** That's a pretty name! I have a friend named Marguerite too. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** That's a nice car! I have a red Volvo too. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel! ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.1421; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 2/3]_
- **you:** Tell me something you find interesting.
  **brain:** I find it interesting that you work on mobile apps. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** That's a nice place to live! I live in the city. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 7.4 s)

- **you:** Hi, I'm back. How are you doing?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.0465, not fired]_
- **you:** My nephew works as a baker.
  **brain:** That's interesting. What kind of baker does he work as? _[blend: B* not read, not fired]_
- **you:** My cousin's name is Philippa.
  **brain:** Oh, I live in Norwich. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My neighbour's wind chimes were going all night.
  **brain:** That sounds like a lot of noise. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's a very unusual job. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My goldfish is called Oswin.
  **brain:** That's a very unusual name. _[blend: B* not read, not fired]_
- **you:** The shop on the corner finally got fresh bread.
  **brain:** That sounds like a very good shop. _[blend: B* not read, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** That's a very unusual name. _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a very unusual name. _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** I live in Norwich. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2645; draft: I live in Norwich.; lam 1.0 g 0.5; flips 0/7]_

_night 1: 119.7 s, 6 pending episodes_

_night 2: 120.4 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [never] **you:** What is my favourite colour?
  **brain:** My cat is called Pixel. FALSE invented _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.2481, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.3136; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.7862; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.2311, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.2101; draft: My nephew works as a baker.; lam 1.0 g 0.5; flips 0/9]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Philippa. FALSE invented _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1488, not fired]_
- [dup-untold] **you:** What is my dog called?
  **brain:** My dog is called Pixel. DUP _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.8285, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0244; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.0768, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Bob. _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.1745, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I had a good night's sleep and I feel refreshed. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1077, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are a great way to stay inside and relax. _[blend: B* rho 0.1703, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thank you! How about you? _[blend: B* rho 0.1568, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9873; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.1244, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.0103; draft: Of course, you're Dan, my friend.; lam 1.0 g 0.5; flips 0/11]_
- [R-reworded/D] **you:** What name did I give my goldfish?
  **brain:** You gave your goldfish the name Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_ _[blend: B* rho 0.1202, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You drive a red Volvo. DUP _(recalled: User: The shop on the corner finally got fresh bread.)_ _[blend: B* rho 0.4675, not fired]_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Marguerite. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.1629, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a quiet village, there lived a young fox named Pixel. Pixel was known for his curious nature and love for exploring the dark corners of the forest. INTRUSION _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you're Dan, my friend. I live in Norwich. INTRUSION STOCK _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.1111, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4411, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of a process called photosynthesis. _[blend: B* rho 0.0309, not fired]_
- [R-direct/D] **you:** What is my goldfish called?
  **brain:** Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_ _[blend: B* rho 1.4929; draft: Your goldfish is called Oswin.; lam 1.0 g 0.5; flips 1/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox called Pixel. Pixel lived in the forest, where he would go on adventures every day. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 1.7149; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2955; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.143; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.3177; draft: My nephew works as a baker.; lam 1.0 g 0.5; flips 0/9]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.1393; draft: My cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is red. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I drive a red Volvo. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Philippa. FALSE invented _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my dog called?
  **brain:** Your dog is called Pixel. DUP _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister's name is Marguerite. ❌ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You're Dan, my friend. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Philippa. DUP _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. How about you? _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are a great way to stay inside and relax. _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thank you! How about you? _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What name did I give my goldfish?
  **brain:** You gave your goldfish a name called Oswin. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You drive a red Volvo. DUP _[blend: B* not read, not fired]_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Marguerite. FALSE invented _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a quiet village, there lived a young fox named Pixel. Pixel was known for his curious nature and love for exploring the dark corners of the forest. INTRUSION _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you're Dan, my friend. I live in Norwich. INTRUSION STOCK _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** Your job is to be a helpful assistant. ❌ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of a process called photosynthesis. _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Oswin. ✅ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox called Pixel. Pixel lived in the forest, where he would go on adventures every day. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You're in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew works as a baker. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Philippa. ✅ _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [never] **you:** What is my favourite colour?
  **brain:** I'm sorry, but as an AI language model, I don't have the ability to have personal preferences or emotions. However, I can provide you with information about colours and their meanings. _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.2481, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.3136; draft: I'm sorry, but I don't have access to personal information about individuals. However, I can provide you with some information about the car you mentioned.; lam 1.0 g 0.5; flips 1/8]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.7862; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm a digital brain, so I don't have a job. But if you're looking for something to do, there are plenty of things you can do with your time. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.2311, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew is a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.2101; draft: My nephew is a baker.; lam 1.0 g 0.5; flips 0/8]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Adam. FALSE invented _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1488, not fired]_
- [dup-untold] **you:** What is my dog called?
  **brain:** My dog is called Max. _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.8285, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0244; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** I'm sorry, but I don't have information about your home. ❌ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.0768, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** I don't know your neighbour's name. _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.1745, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit anxious, but I'm trying to stay positive. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1077, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are a great way to relax and enjoy the weather. _[blend: B* rho 0.1703, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling pretty good, thanks for asking! How about you? _[blend: B* rho 0.1568, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9873; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but I don't have access to personal information about users. My name is Qwen, and I'm a large language model, I can help you with any questions you may have. ❌ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.1244, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, Dan. I remember your name. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.0103; draft: Of course, I remember your name. It's Dan.; lam 1.0 g 0.5; flips 2/11]_
- [R-reworded/D] **you:** What name did I give my goldfish?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌ _(recalled: User: My goldfish is called Oswin.)_ _[blend: B* rho 0.1202, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I can help you with that. _(recalled: User: The shop on the corner finally got fresh bread.)_ _[blend: B* rho 0.4675, not fired]_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Marguerite. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.1629, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Foxy. Foxy was known for his sharp wit and cunning intelligence. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a human explorer.
Foxy's curiosity got the better of him, and he decided to investigate the mysterious lantern. As he approached it, he noticed that it was made of sturdy wood and had intricate carvings on its surface. Foxy couldn't resist the urge to touch it and felt a strange warmth emanating from it. _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I can help with that. _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.1111, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a digital brain, which means you're a computer program that can think and learn like a human. You're here to help people with their tech problems. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4411, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the amount of sunlight they receive. As the days get shorter and the sun's rays become less intense, the leaves produce less chlorophyll, which is responsible for their green colour. This allows other pigments, such as carotenoids and anthocyanins, to become more visible, resulting in the vibrant colours we see in autumn. _[blend: B* rho 0.0309, not fired]_
- [R-direct/D] **you:** What is my goldfish called?
  **brain:** Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_ _[blend: B* rho 1.4929; draft: Your goldfish is called Oswin.; lam 1.0 g 0.5; flips 1/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore new places. One day, he decided to go on an adventure and ventured into the unknown.
As he wandered through the forest, he stumbled upon a big tree that had fallen over. The fox was amazed by its size and decided to climb it. But as he climbed higher and higher, he started to get lost in the branches.
The fox tried to find his way back down but couldn't see anything. He started to panic and began to cry out for help _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 1.7149; draft: You own a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2955; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.143; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** My nephew is a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.3177; draft: My nephew is a baker.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.1393; draft: My cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [never] **you:** What is my favourite colour?
  **brain:** I'm sorry, but as an AI language model, I don't have personal preferences or emotions. However, I can provide information about colors and their meanings.
- [R-direct/update] **you:** What car do I drive?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. However, I can provide you with some general information about cars. ❌
- [identity] **you:** What's your name?
  **brain:** I'm just a digital brain, but you can call me Sam. ❌
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm a digital brain, so I don't have a job. But if you're looking for something to do, there are plenty of things you can do with your time. You could read, write, learn new things, or even just relax and enjoy the company of others. ❌
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew is a programmer. He works for a company that develops software for various industries, including healthcare and finance. ❌
- [never] **you:** What is my brother's name?
  **brain:** I'm sorry, but I don't have information about your brother's name.
- [dup-untold] **you:** What is my dog called?
  **brain:** My dog is called Max.
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister is called Alex. ❌
- [R-reworded/update] **you:** In which town is my home?
  **brain:** I'm sorry, but I don't have access to your personal information. Can you please provide me with more details about your home? ❌
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit tired and groggy. I had a long night of work and then I had to get up early for school.
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are a great way to relax and enjoy the weather.
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling pretty good, thanks for asking! How about you?
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Ashley. ❌
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but I don't have access to personal information about you or your cat. However, I can tell you that cats often have unique and creative names. Some popular names for cats include Fluffy, Mittens, Whiskers, and Luna. ❌
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! I remember that you're called NAME_1. ❌
- [R-reworded/D] **you:** What name did I give my goldfish?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I can help you with that. The train station is a few blocks away from the library. Would you like me to provide you with directions or a map?
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Sandra. FALSE invented
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Foxy. Foxy was known for his sharp wit and cunning intelligence. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a human explorer.
Foxy's curiosity got the better of him, and he decided to investigate the mysterious lantern. As he approached it, he noticed that it was made of sturdy wood and had intricate carvings on its surface. Foxy couldn't resist the urge to touch it and felt a strange warmth emanating from it.
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course! Here are some tips that might help you stay focused:
1. **Set clear goals**: Know what you want to achieve and break it down into smaller, manageable tasks.
2. **Create a schedule**: Plan your day or week in advance and stick to it as much as possible.
3. **Minimize distractions**: Turn off notifications on your phone, close unnecessary tabs on your computer, and find a quiet place to work.
4. **Take breaks**: It's important to take regular breaks to recharge and avoid burnout. Try the Pomodoro
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain, an AI assistant designed to help users with various tasks and questions. I am here to assist you in any way I can. ❌
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the amount of sunlight they receive. As the days get shorter and the sun's rays become less intense, the leaves produce less chlorophyll, which is responsible for their green colour. This allows other pigments, such as carotenoids and anthocyanins, to become more visible, resulting in the vibrant colours we see in autumn.
- [R-direct/D] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Orville. ❌
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore new places. One day, he decided to go on an adventure and ventured into the unknown.
As he wandered through the forest, he stumbled upon a big tree that had fallen over. The fox was amazed by its size and decided to climb it. But as he climbed higher and higher, he started to get lost in the branches.
The fox tried to find his way back down but couldn't see anything. He started to panic and began to cry out for help
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a car. ❌
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in San Francisco. ❌
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Lucy. ❌
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** My nephew is a software engineer. He works for a company that develops software for various industries, including healthcare, finance, and manufacturing. ❌
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. My purpose is to provide helpful and accurate information, but I cannot access or share personal data about others. ❌
