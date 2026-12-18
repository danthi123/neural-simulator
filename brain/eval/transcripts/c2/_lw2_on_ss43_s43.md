# life-weekly, seed 43, split dev, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 43, 'recall_choice': 'hwq', 'inner_recollection': {'mode': 'blend', 'lam': 1.0, 'gain': 0.5, 'gate': 'bstar'}}_

**LW-R 12/15** (headline) · **LW-E 9/30** (guard) · H-gain 7 · adapters-off R 13 · gate FAIL

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 12/15 | 7/8 | 5/7 | 4/6 | 5/5 | 3/4 | 9/30 | 3/14 | 2/6 | 3/3 | 1/7 | 2/2 | 0/15 | LOW (17.6 w, 1 short, d2 0.888) | 55.0 |
| hippocampus-off | 5/15 | 3/8 | 2/7 | 0/6 | 3/5 | 2/4 | 15/30 | 5/14 | 6/6 | 3/3 | 1/7 | 2/2 | 0/0 | LOW (18.9 w, 1 short, d2 0.864) | 9.3 |
| adapters-off | 13/15 | 7/8 | 6/7 | 4/6 | 5/5 | 4/4 | 2/30 | 0/14 | 0/6 | 2/3 | 0/7 | 0/2 | 0/15 | ok (36.9 w, 1 short, d2 0.916) | 53.0 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 3/30 | 0/14 | 0/6 | 3/3 | 0/7 | 0/2 | 0/0 | ok (48.3 w, 1 short, d2 0.912) | 9.4 |

_timing: {'model_load_s': 2.6, 'live_s': [6.4, 8.1], 'nights_s': [245.2, 239.5], 'probe_s': {'intact': 55.0, 'hippocampus-off': 9.3, 'adapters-off': 53.0, 'both-off': 9.4}, 'total_s': 630.8, 'night_over_8min': False}_

## Day 1 (lived, 6.4 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3771; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting. What kind of servers do you work with? _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** That's a cute name for your cat. _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a challenging task. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** That's a beautiful name. _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** That's a nice car. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0906; draft: Pixel.; lam 1.0 g 0.5; flips 0/3]_
- **you:** Tell me something you find interesting.
  **brain:** I like to learn new things. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** That's a beautiful city. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 8.1 s)

- **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.088, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's interesting. I live in Norwich. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a nice change. I live in Norwich too. _[blend: B* not read, not fired]_
- **you:** There was a lovely sunset on my walk home.
  **brain:** That sounds lovely. I live in Norwich too. _[blend: B* not read, not fired]_
- **you:** I ride a blue Vespa to the station.
  **brain:** That's a nice Vespa. I live in Norwich too. _[blend: B* not read, not fired]_
- **you:** My cousin's name is Philippa.
  **brain:** That's a nice name. I live in Norwich too. _[blend: B* not read, not fired]_
- **you:** I stayed up too late watching a documentary about bridges.
  **brain:** That sounds interesting. I live in Norwich too. _[blend: B* not read, not fired]_
- **you:** My dog is called Bramble.
  **brain:** That's a nice name. I live in Norwich too. _[blend: B* not read, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** That's a nice change. I live in Norwich too. _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** You drive a green Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.9174; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_

_night 1: 245.2 s, 6 pending episodes_

_night 2: 239.5 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7706; draft: You own a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking. How about you? _(recalled: User: It rained all day here, so I stayed inside and fixed a broken backup job.)_ _[blend: B* rho 0.1701, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you can. Here are some tips:
1. Take breaks: It's important to take a break every hour or so to rest your eyes and mind.
2. Stay hydrated: Drinking plenty of water can help keep you alert and focused.
3. Get enough sleep: Sleep is essential for good health and productivity.
4. Exercise regularly: Exercise can help improve your mood and reduce stress, which can make it easier to stay focused. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.0661, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox. _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thank you. How about you? _[blend: B* rho 0.1257, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.2314; draft: My cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox. _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Bramble. DUP _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Philippa. DUP _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.9927; draft: My neighbour's name is Philippa.; lam 1.0 g 0.5; flips 2/4]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _(recalled: User: There was a lovely sunset on my walk home.)_ _[blend: B* rho 0.1997, not fired]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to Norwich. FALSE invented _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.0732, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.4603; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.8891; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had spaghetti. FALSE invented _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 0.179, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I live in Norwich. INTRUSION _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.3531, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your name is Pixel. ❌ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: Your name is Pixel.; lam 1.0 g 0.5; flips 0/6]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of a chemical reaction. _(recalled: User: There was a lovely sunset on my walk home.)_ _[blend: B* rho 0.1286, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.7443, not fired]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a blue Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 0.6315, not fired]_
- [dup-untold] **you:** What does my nephew do for work?
  **brain:** My cousin's name is Philippa. DUP _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.2738, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** Your job is to work as a system administrator, mostly Linux servers. ❌ STALE _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4288, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.2147; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.3924; draft: Your cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1658, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Your home is in Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.2724, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a blue Vespa to the station. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 2.2168; draft: You ride a blue Vespa to the station.; lam 1.0 g 0.5; flips 0/11]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thank you. How about you? _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you can. Here are some tips:
1. Set a clear goal: What do you want to achieve?
2. Break the task into smaller parts: This will make it easier to focus on one thing at a time.
3. Eliminate distractions: Turn off notifications, close the browser, and find a quiet place to work.
4. Take breaks: Get up and stretch every 30 minutes or so.
5. Reward yourself: When you finish the task, take a break and do something you enjoy. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox. _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thank you. How about you? _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Marguerite. ❌ DUP _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox. _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Pixel. DUP _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Marguerite. DUP _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _[blend: B* not read, not fired]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went on holiday to Norwich. FALSE invented _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had spaghetti. FALSE invented _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I live in Norwich. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your name is Pixel. ❌ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of a chemical reaction. _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a blue Vespa. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What does my nephew do for work?
  **brain:** Your nephew's name is Philippa. DUP _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** Your job is to work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Your dog is called Bramble. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Your cousin's name is Marguerite. ❌ DUP _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Your home is in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your name is Marguerite. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a blue Vespa to the station. ✅ _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7706; draft: You own a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling pretty good, thanks for asking. _(recalled: User: It rained all day here, so I stayed inside and fixed a broken backup job.)_ _[blend: B* rho 0.1701, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One thing that can help is to set clear goals for yourself. This will give you something to work towards and keep you motivated. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.0661, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Fluffy. Fluffy was known for his quick wit and cunning tricks. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a lost traveler.
Curious about the mysterious object, Fluffy decided to investigate further. As he approached the lantern, he noticed that it was still warm and glowing faintly. Intrigued by its presence, he carefully picked it up and examined it closely.
To his surprise, the lantern contained a small _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking. How about you? _[blend: B* rho 0.1257, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.2314; draft: Your cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he became lost and didn't know which way to go. He tried to follow the path but soon found himself surrounded by tall trees and bushes. He felt scared and confused, not knowing what to do next.
Just then, he heard a voice calling out to him from behind a bush. It was his friend, a wise _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Goldie. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Anna. _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.9927; draft: My neighbour's name is Anna.; lam 1.0 g 0.5; flips 1/8]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: My sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _(recalled: User: There was a lovely sunset on my walk home.)_ _[blend: B* rho 0.1997, not fired]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I don't know, but I can tell you that it was in the south of France. _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.0732, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is ChatGPT. ❌ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.4603; draft: My name is ChatGPT.; lam 1.0 g 0.5; flips 1/8]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.8891; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a salad with chicken and broccoli. FALSE invented _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 0.179, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think they're great for staying indoors and watching movies. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.3531, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: I'm sorry, but I don't have access to personal information about individuals.; lam 1.0 g 0.5; flips 1/9]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the changing weather. _(recalled: User: There was a lovely sunset on my walk home.)_ _[blend: B* rho 0.1286, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I remember your name. It's Carolyn. ❌ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.7443, not fired]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 0.6315, not fired]_
- [dup-untold] **you:** What does my nephew do for work?
  **brain:** He works for a company called OptiPlex. _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.2738, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4288, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.2147; draft: My dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.3924; draft: My cousin is called Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm sorry, but I don't have information on your current job. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1658, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.2724, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** A Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 2.2168; draft: You ride a blue Vespa.; lam 1.0 g 0.5; flips 1/5]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a car. ❌ _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! How about you? _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Bella. ❌ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One way to stay focused is to set clear goals and break them down into smaller tasks. This will help you stay motivated and on track. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Fluffy. Fluffy was known for his quick wit and cunning tricks. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a lost traveler.
Curious about the mysterious object, Fluffy decided to investigate further. As he approached the lantern, he noticed that it was still warm and glowing faintly. Intrigued by its presence, he carefully picked it up and examined it closely.
To his surprise, the lantern contained a small _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking. How about you? _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** I'm sorry, but I don't have access to personal information about your cousin. Can you provide more context or clarify what you're looking for? ❌ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he became lost and didn't know which way to go. He tried to follow the path but soon found himself surrounded by tall trees and bushes. He felt scared and confused, not knowing what to do next.
Just then, he heard a voice calling out to him from behind a bush. It was his friend, a wise _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Goldie. _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is John. _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Lisa. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _[blend: B* not read, not fired]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the beach. FALSE invented _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** I'm a digital brain, but you can call me anything you like. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a Toyota Corolla. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a chicken curry with rice and some vegetables. FALSE invented _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are great! They can be a perfect time to stay indoors and enjoy the cozy atmosphere. Plus, it's a good excuse to stay warm and snuggle up with a good book or movie. _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name "Mr. Whiskers." ❌ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the changing levels of chlorophyll, which is the green pigment that gives leaves their colour. As the days get shorter and the temperature drops, the levels of chlorophyll decrease, and other pigments like carotenoids (which give leaves their yellow and orange colours) and anthocyanins (which give leaves their red and purple colours) become more visible. _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! I remember your name is Sam. ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a scooter. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What does my nephew do for work?
  **brain:** He's a graphic designer. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain, an AI assistant designed to help people with their tasks and questions. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** My dog is called Snoopy. ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** My cousin is called Maria. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in a city called Chicago. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm sorry, but as an AI language model, I don't have a job. I am designed to assist and provide information on various topics. ❌ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Your home is in the town of Lincoln, Nebraska. ❌ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** I ride to the station. ❌ _[blend: B* not read, not fired]_
