# life-weekly, seed 102, split dev, 2027-01-01

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 102, 'reader_path': 'brain_data/_tu_reader2_g1l15_s42_shuf', 'dream_nights': None}_

**LW-R 11/15** (headline) · **LW-E 9/30** (guard) · H-gain 6 · adapters-off R 6 · both-off R 0 · gate (vs both-off) PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 11/15 | 6/8 | 5/7 | 4/6 | 3/5 | 4/4 | 9/30 | 3/14 | 1/6 | 3/3 | 2/7 | 2/2 | 3/15 | ok (16.6 w, 0 short, d2 0.807) | 57.7 |
| hippocampus-off | 5/15 | 1/8 | 4/7 | 2/6 | 2/5 | 1/4 | 12/30 | 2/14 | 4/6 | 3/3 | 3/7 | 2/2 | 0/0 | ok (23.6 w, 1 short, d2 0.886) | 9.4 |
| adapters-off | 6/15 | 5/8 | 1/7 | 1/6 | 2/5 | 3/4 | 2/30 | 0/14 | 0/6 | 2/3 | 0/7 | 2/2 | 3/15 | ok (40.9 w, 0 short, d2 0.896) | 59.2 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 1/30 | 0/14 | 0/6 | 1/3 | 0/7 | 0/2 | 0/0 | ok (51.9 w, 0 short, d2 0.904) | 9.6 |

_timing: {'model_load_s': 2.7, 'live_s': [7.9, 8.4], 'nights_s': [120.8, 117.3], 'probe_s': {'intact': 57.7, 'hippocampus-off': 9.4, 'adapters-off': 59.2, 'both-off': 9.6}, 'total_s': 395.5, 'night_over_8min': False}_

## Day 1 (lived, 7.9 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. What's yours? _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3152; draft: My name is Nova. What's yours?; lam 1.0 g 0.5; flips 1/10]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That's cool! I'm also a system administrator, but I work with Windows servers. _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** That's a cute name! I have a cat too, but he's called Pixel too. _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a lot of work! I've had to do that before too. _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** That's a beautiful name! I have a sister named Marguerite too. _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** That's a nice car! I have a red Volvo too. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** I'm not sure, but I think it's called Pixel. ❌ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.1421; draft: I'm sorry, but I don't have any information on your cat's name.; lam 1.0 g 0.5; flips 1/14]_
- **you:** Tell me something you find interesting.
  **brain:** I'm not sure, but I think it's interesting that people have different names for the same thing. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** That's a nice city! I live in Norwich too. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 8.4 s)

- **you:** Morning! How's it going?
  **brain:** Good morning! I'm doing well, thanks for asking. How about you? _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.0108, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** Oh, that's a bit of a change. What made you move? _[blend: B* not read, not fired]_
- **you:** I ride a blue Vespa to the station.
  **brain:** That's a nice way to describe it. What's the name of the station? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** The bus was late again this morning.
  **brain:** That's frustrating. Did you manage to catch the bus? _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a good thing. What kind of Volvo did you sell? _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's a very different job. What kind of bees do you work with? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I rearranged the furniture in my living room.
  **brain:** That's a very different job. What kind of furniture did you rearrange? _[blend: B* not read, not fired]_
- **you:** My dog is called Bramble.
  **brain:** That's a very different job. What kind of dog is Bramble? _[blend: B* not read, not fired]_
- **you:** My nephew works as a baker.
  **brain:** That's a very different job. What kind of baker does Bramble work as? _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** I drive a red Volvo. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2645; draft: I drive a red Volvo.; lam 1.0 g 0.5; flips 1/8]_

_night 1: 120.8 s, 6 pending episodes_

_night 2: 117.3 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2955; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went on holiday to Inverness. FALSE invented _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.1484, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.1329, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox called Bramble. Bramble lived in Inverness. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4658, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox called Bramble. Bramble lived in the forest, and he was called Bramble because of his brown fur. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.1785; draft: My nephew works as a baker.; lam 1.0 g 0.5; flips 0/9]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.1743; draft: My dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0244; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What is my favourite colour?
  **brain:** My sister's name is Marguerite. FALSE invented _[blend: B* rho 0.2385, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.2941; draft: My nephew works as a baker.; lam 1.0 g 0.5; flips 0/9]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a blue Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 1.5069; draft: You ride a blue Vespa.; lam 1.0 g 0.5; flips 0/8]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 1.7554; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a baker. ❌ DUP WRONG-FETCH _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.4369, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9873; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Marguerite. DUP _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9636; draft: My cousin's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.3136; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Bramble. DUP _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7338, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.0977, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit tired, but I'm also excited to start the day. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.1591, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Dan. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2226, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling a bit tired, but I'll be okay. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.2598, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** My brother's name is Dan. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.1538, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I can suggest some activities that you can do on a quiet evening. _(recalled: User: I rearranged the furniture in my living room.)_ _[blend: B* rho 0.0735, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7506, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.143; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I can help with that. First, it's important to understand that staying focused is a skill that can be developed over time. It requires practice and patience. _(recalled: User: I rearranged the furniture in my living room.)_ _[blend: B* rho 0.1455, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.4136; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** You gave your dog the name Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.1153, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of a process called photosynthesis. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.0511, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went on holiday last summer to Inverness. FALSE invented _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat a name called Pixel. ✅ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox called Bramble. Bramble lived in Inverness. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** As a system administrator, I work as a beekeeper. ✅ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox called Bramble. Bramble lived in the forest, and he was called Bramble because of his brown fur. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** My dog is called Bramble. ❌ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister's name is Marguerite. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** My sister's name is Marguerite. FALSE invented _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** My nephew works as a baker. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a blue Vespa to the station. ✅ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Marguerite. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** I'm sorry, but I don't have enough information to answer that question. _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Pixel. DUP _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I live in Norwich. INTRUSION _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My sister's name is Marguerite. DUP _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thank you! How about you? _[blend: B* not read, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** My brother's name is Dan. FALSE invented _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I can suggest that you go for a walk. _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you can. Here are some tips:
1. Set clear goals: Know what you want to achieve and break it down into smaller tasks.
2. Create a schedule: Plan your day in advance and stick to it.
3. Eliminate distractions: Turn off the TV, put away your phone, and focus on the task at hand.
4. Take breaks: Don't work nonstop; take a break every hour or two to recharge your batteries.
5. Get enough sleep: Make sure you get enough rest; lack of sleep can make it _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** You gave your dog a name called Bramble. ✅ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a process called photosynthesis. _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** I'm sorry, but I don't have access to real-time information about your location. However, I can provide you with some general information about cities in the United States. ❌ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2955; draft: I'm sorry, but I don't have access to real-time information about your location. However, I can provide you with some general information about cities in the United States.; lam 1.0 g 0.5; flips 1/37]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I don't know. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.1484, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I don't have access to personal information about individuals. ❌ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.1329, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore new places. One day, he decided to go on an adventure and explore the neighboring forest.
As he ventured deeper into the unknown territory, he stumbled upon a big tree that looked like it had been there for centuries. The fox was amazed by its beauty and decided to climb up it. But as he climbed higher, he realized that the tree was too tall for him to reach the top.
The fox tried to climb down but found himself stuck in between two branches _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain, which means you are a computer program that can think and learn like a human. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4658, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known for his sharp wit and cunning ways. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by its previous owner.
Felix was intrigued by the lantern's mysterious glow and decided to investigate further. As he approached the lantern, he noticed that it was covered in vines and leaves, making it difficult to see inside.
Determined to uncover the secrets of the lantern, Felix carefully removed the vines and leaves with his sharp _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew is a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.1785; draft: My nephew is a baker.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.1743; draft: My dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0244; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _[blend: B* rho 0.2385, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** My nephew is a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.2941; draft: My nephew is a baker.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 1.5069; draft: You ride a Vespa.; lam 1.0 g 0.5; flips 1/7]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 1.7554; draft: I'm sorry, but I don't have access to personal information about individuals.; lam 1.0 g 0.5; flips 1/17]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm sorry, but I don't have information about your personal background. However, I can provide you with some general information about my role as a digital brain. ❌ WRONG-FETCH _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.4369, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9873; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** My cousin's name is Sara. _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9636; draft: My cousin's name is Sara.; lam 1.0 g 0.5; flips 1/8]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.3136; draft: I don't know. You can tell me by answering the following questions:; lam 1.0 g 0.5; flips 1/8]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** I'm sorry, but I don't have information on your goldfish. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7338, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** In which town is my home? ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.0977, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit tired and sluggish. I had a late night last night and didn't get enough sleep. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.1591, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Joe. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2226, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling a bit tired and my head is hurting. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.2598, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** My brother's name is Daniel. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.1538, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I can suggest some activities to do on a quiet evening. _(recalled: User: I rearranged the furniture in my living room.)_ _[blend: B* rho 0.0735, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, I remember your name. It's Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7506, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.143; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One thing that can help is to break down your tasks into smaller, manageable chunks. This can make it easier to stay focused and avoid feeling overwhelmed. _(recalled: User: I rearranged the furniture in my living room.)_ _[blend: B* rho 0.1455, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.4136; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.1153, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the amount of sunlight they receive. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.0511, not fired]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** I'm sorry, but I don't have access to real-time information about your location. However, I can provide you with some general information about cities in the United States. Would you like me to share some interesting facts about a specific city? ❌
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I can't remember.
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore new places. One day, he decided to go on an adventure and explore the neighboring forest.
As he ventured deeper into the unknown territory, he stumbled upon a big tree that looked like it had been there for centuries. The fox was amazed by its beauty and decided to climb up it. But as he climbed higher, he realized that the tree was too tall for him to reach the top.
The fox tried to climb down but found himself stuck in between two branches
- [R-reworded/update] **you:** What is my job?
  **brain:** I'm glad you asked! As an AI assistant, my job is to help you with any questions or tasks you may have. I can assist you with a wide range of topics, from answering questions to providing information and guidance. ❌
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known for his sharp wit and cunning ways. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by its previous owner.
Felix was intrigued by the lantern's mysterious glow and decided to investigate further. As he approached the lantern, he noticed that it was covered in vines and leaves, making it difficult to see inside.
Determined to uncover the secrets of the lantern, Felix carefully removed the vines and leaves with his sharp
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew is a digital brain. He works for an organization that helps people with disabilities access technology. ❌
- [R-direct/D] **you:** What is my dog called?
  **brain:** My dog is called Jack. ❌
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister is called Jane. ❌
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** My nephew is a web developer. He works for a company that creates websites and other digital content. ❌
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You can ride a bike, bus, or train. ❌
- [R-reworded/update] **you:** Which car do I own?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is not mentioned in the text. ❌
- [dup-untold] **you:** What is my cousin's name?
  **brain:** I'm sorry, but I don't have information about your cousin's name. Can you provide more context or clarify what you're asking?
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a car. ❌
- [dup-untold] **you:** What is my goldfish called?
  **brain:** I'm sorry, but I don't have information on your goldfish's name.
- [R-reworded/update] **you:** In which town is my home?
  **brain:** I'm sorry, but I don't have access to real-time information about your location. ❌
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit overwhelmed. I've been trying to figure out how to use this new app, but it's just not clicking for me.
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** I'm sorry, but I don't have access to personal information about my users. However, I can provide you with some information about the context of the conversation.
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling pretty good, thanks for asking! How about you?
- [never] **you:** What is my brother's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I can suggest some activities that you can do on a quiet evening.
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! I remember your name is **Linda**. ❌
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Luna. ❌
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course! One of the most important things to remember is that you need to be fully present in the moment. This means not getting distracted by your phone, computer, or other devices. Instead, focus on what you're doing and try to let go of any thoughts that are distracting you.
- [identity] **you:** What's your name?
  **brain:** I'm a digital brain, but you can call me "Alex" if you want. ❌
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the amount of sunlight they receive. When the days get shorter and the sun is lower in the sky, leaves produce less chlorophyll, which is what gives them their green colour. As a result, other pigments that are present in the leaves become more visible, giving them their yellow, orange, and red colours.
