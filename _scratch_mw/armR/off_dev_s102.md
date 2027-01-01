# life-weekly, seed 102, split dev, 2027-01-01

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 102, 'reader_path': None, 'dream_nights': None}_

**LW-R 11/15** (headline) · **LW-E 7/30** (guard) · H-gain 7 · adapters-off R 10 · both-off R 0 · gate (vs both-off) PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 11/15 | 6/8 | 5/7 | 4/6 | 3/5 | 4/4 | 7/30 | 2/14 | 0/6 | 3/3 | 2/7 | 2/2 | 2/15 | LOW (17.7 w, 0 short, d2 0.769) | 57.1 |
| hippocampus-off | 4/15 | 2/8 | 2/7 | 0/6 | 3/5 | 1/4 | 14/30 | 4/14 | 3/6 | 3/3 | 4/7 | 2/2 | 0/0 | LOW (10.9 w, 3 short, d2 0.623) | 7.0 |
| adapters-off | 10/15 | 6/8 | 4/7 | 3/6 | 4/5 | 3/4 | 3/30 | 0/14 | 0/6 | 3/3 | 0/7 | 2/2 | 2/15 | LOW (38.6 w, 2 short, d2 0.916) | 57.0 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 2/30 | 0/14 | 0/6 | 2/3 | 0/7 | 0/2 | 0/0 | ok (46.0 w, 1 short, d2 0.94) | 8.9 |

_timing: {'model_load_s': 2.7, 'live_s': [7.5, 8.6], 'nights_s': [118.3, 115.7], 'probe_s': {'intact': 57.1, 'hippocampus-off': 7.0, 'adapters-off': 57.0, 'both-off': 8.9}, 'total_s': 385.3, 'night_over_8min': False}_

## Day 1 (lived, 7.5 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. What's yours? _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3771; draft: My name is Nova. What's yours?; lam 1.0 g 0.5; flips 1/10]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting! I'm not very familiar with Linux, but I've heard it's a powerful operating system. _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** That's a cute name! I have a cat too, but she's named Luna. _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a lot of work! I'm not very good at fixing things, but I've learned a lot about Linux. _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** That's a pretty name! I have a sister named Marguerite too. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** That's a nice car! I have a red Volvo too. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel! ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0906; draft: Pixel.; lam 1.0 g 0.5; flips 2/3]_
- **you:** Tell me something you find interesting.
  **brain:** I'm not very good at finding interesting things, but I've learned a lot about Linux. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** That's a nice place! I live in Norwich too. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 8.6 s)

- **you:** Morning! How's it going?
  **brain:** Good morning! I'm doing well, thanks for asking. How about you? _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.2046, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** That's great! Inverness is a beautiful city. I live in Norwich. _[blend: B* not read, not fired]_
- **you:** I ride a blue Vespa to the station.
  **brain:** That sounds like a fun way to get around. I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** The bus was late again this morning.
  **brain:** That's frustrating. I drive a red Volvo, so I can fix it if it breaks down. _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a good move. I drive a red Volvo, so I can fix it if it breaks down. _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's a unique job. I work as a system administrator, mostly Linux servers. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I rearranged the furniture in my living room.
  **brain:** That sounds like a good way to make the room more comfortable. I rearrange servers, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** My dog is called Bramble.
  **brain:** That's a nice name. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** My nephew works as a baker.
  **brain:** That's a nice job. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** You drive a green Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2114; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_

_night 1: 118.3 s, 6 pending episodes_

_night 2: 115.7 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to Norwich. FALSE invented _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.1134, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: You gave your cat the name Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox called Bramble. Bramble was called Bramble because he was called Bramble. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4551, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox called Bramble. Bramble was called Bramble because he was called Bramble. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.187; draft: My nephew works as a baker.; lam 1.0 g 0.5; flips 0/9]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.3166; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: Her name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is called Bramble. FALSE invented _[blend: B* rho 0.2357, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.1071; draft: My nephew works as a baker.; lam 1.0 g 0.5; flips 0/9]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 1.5684; draft: You ride a Vespa.; lam 1.0 g 0.5; flips 0/7]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7972; draft: You own a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a baker. ❌ DUP WRONG-FETCH _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2903, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Marguerite. DUP _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.7683, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2184; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Goldie. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Bramble is called Bramble. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.0636, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit tired, but I'm also excited to start the day. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.1812, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is called Dan. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2235, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling a bit tired, but otherwise, I'm doing well. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 1.1509; draft: I'm feeling a bit tired, but otherwise, I'm doing well.; lam 1.0 g 0.5; flips 0/16]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Dan. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.1863, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I can suggest some activities to do on a quiet evening. _(recalled: User: I rearranged the furniture in my living room.)_ _[blend: B* rho 0.057, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7443, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are some tips:
1. Create a distraction-free environment.
2. Set clear goals and priorities.
3. Take breaks to avoid burnout.
4. Use technology to your advantage, such as apps that help you stay organized or focused. _(recalled: User: I rearranged the furniture in my living room.)_ _[blend: B* rho 0.1296, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.4603; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.0435; draft: You gave your dog the name Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a process called chlorophyll. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.1014, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went on holiday to Norwich. FALSE invented _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox called Bramble. Bramble was called Bramble because he was called Bramble. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're Dan, a young digital brain. ❌ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox called Bramble. Bramble was called Bramble because he was called Bramble. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister's name is Marguerite. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is called Bramble. FALSE invented _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** His job is called Bramble. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a blue Vespa to the station. ✅ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a baker. ❌ DUP _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Marguerite. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** My cousin's name is called Bramble. DUP _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Bramble. DUP _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Your home is called Bramble. ❌ _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! How about you? _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is called Bramble. DUP _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking. How about you? _[blend: B* not read, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** My brother's name is called Bramble. FALSE invented _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I live in Norwich. INTRUSION _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you're Dan, my friend. STOCK _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** You gave Bramble a name. ✅ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a process called chlorophyll. _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the beach. FALSE invented _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.1134, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but I don't have access to personal information about your cat. ❌ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: I'm sorry, but I don't have access to personal information about your cat.; lam 1.0 g 0.5; flips 2/18]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked through the trees, he came across a big river. He wanted to cross it, but he didn't know how. He tried to jump over it, but he fell into the water and got lost.
He swam for a long time until he found a small island where he could rest. There, he met some friendly animals who helped him _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a digital brain, which means you're responsible for managing and maintaining the systems that keep our online world running smoothly. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4551, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known for his quick wit and cunning tricks. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a traveler long ago.
Felix was intrigued by the lantern's glow and decided to investigate further. As he approached the lantern, he noticed that it was covered in vines and leaves. He carefully removed them and discovered that the lantern was still functional.
Excited by his discovery, Felix took the lantern back to his den _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.187; draft: My nephew works as a baker.; lam 1.0 g 0.5; flips 0/9]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.3166; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: My sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _[blend: B* rho 0.2357, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew is a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.1071; draft: Your nephew is a baker.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 1.5684; draft: You ride a Vespa.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7972; draft: You own a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌ WRONG-FETCH _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2903, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Jean. _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.7683, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2184; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called "Bubbles". _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You are in a town called [insert town name here]. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.0636, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit tired and groggy. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.1812, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** I'm sorry, but I don't have information about your neighbour's name. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2235, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling a bit tired and groggy. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 1.1509; draft: I'm feeling a bit tired and groggy.; lam 1.0 g 0.5; flips 0/12]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Charles. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.1863, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure! How about trying a new recipe or watching a movie? _(recalled: User: I rearranged the furniture in my living room.)_ _[blend: B* rho 0.057, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, I remember your name. It's Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7443, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One thing that can help is to break your tasks into smaller, more manageable chunks. This can make it easier to stay focused and avoid feeling overwhelmed. _(recalled: User: I rearranged the furniture in my living room.)_ _[blend: B* rho 0.1296, not fired]_
- [identity] **you:** What's your name?
  **brain:** Nova here. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.4603; draft: My name is Nova.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** You gave your dog the name "Bramble". ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.0435; draft: Your dog's name is not mentioned in the text.; lam 1.0 g 0.5; flips 2/12]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the decrease in daylight and the increase in temperature. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.1014, not fired]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** I'm sorry, but as an AI language model, I don't have access to your personal information. However, you can find out by asking someone who knows you or by using a search engine. ❌
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the beach. FALSE invented
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but as an AI language model, I don't have access to personal information about individuals. ❌
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked through the trees, he came across a big river. He wanted to cross it, but he didn't know how. He tried to jump over it, but he fell into the water and got lost.
He swam for a long time until he found a small island where he could rest. There, he met some friendly animals who helped him
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain, and your job is to help people with their questions and provide information. ❌
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known for his quick wit and cunning tricks. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a traveler long ago.
Felix was intrigued by the lantern's glow and decided to investigate further. As he approached the lantern, he noticed that it was covered in vines and leaves. He carefully removed them and discovered that the lantern was still functional.
Excited by his discovery, Felix took the lantern back to his den
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew is a digital brain. He works for a company that creates software and applications for businesses. ❌
- [R-direct/D] **you:** What is my dog called?
  **brain:** My dog is called Jack. ❌
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister is called Jane. ❌
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew is a web developer. ❌
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You can ride a bike, bus, or train to the station. ❌
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a 2019 Toyota Camry. ❌
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm sorry, but as an AI language model, I don't have a job. ❌
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is not provided in the text. ❌
- [dup-untold] **you:** What is my cousin's name?
  **brain:** I'm sorry, but I don't have information about your cousin's name. Can you provide more context or clarify what you're asking?
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a car. ❌
- [dup-untold] **you:** What is my goldfish called?
  **brain:** I'm sorry, but I don't have information about your goldfish.
- [R-reworded/update] **you:** In which town is my home?
  **brain:** I'm sorry, but as an AI language model, I don't have access to your personal information. However, you can try asking the local authorities or checking online resources for the location of your home. ❌
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I had a good night's sleep and woke up feeling refreshed. How about you?
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** I'm sorry, but I don't have access to personal information about your neighbours. Is there anything else I can help you with?
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! How about you?
- [never] **you:** What is my brother's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure! You could try reading a book, taking a walk in nature, or watching a movie.
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! It's a pleasure to see you again. How are you doing today? ❌
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Luna. ❌
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One way to stay focused is to break down your tasks into smaller, manageable chunks. This can help you avoid feeling overwhelmed and give you a sense of accomplishment as you complete each task.
- [identity] **you:** What's your name?
  **brain:** I'm a digital brain, but you can call me "ChatGPT". ❌
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Your dog's name is not mentioned in the provided text. ❌
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the decrease in daylight and the increase in temperature. The chlorophyll, which gives leaves their green colour, breaks down and is no longer produced. This allows other pigments to become visible, such as carotenoids (yellow and orange) and anthocyanins (red).
