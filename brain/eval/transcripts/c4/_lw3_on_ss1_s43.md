# life-weekly, seed 43, split dev, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 1, 'recall_choice': 'hwq_led', 'inner_recollection': {'mode': 'blend', 'lam': 1.0, 'gain': 0.5, 'gate': 'bstar'}}_

**LW-R 11/15** (headline) · **LW-E 6/30** (guard) · H-gain 5 · adapters-off R 11 · gate FAIL

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 11/15 | 7/8 | 4/7 | 3/6 | 4/5 | 4/4 | 6/30 | 1/14 | 1/6 | 3/3 | 1/7 | 2/2 | 2/15 | ok (19.3 w, 1 short, d2 0.898) | 52.2 |
| hippocampus-off | 6/15 | 3/8 | 3/7 | 0/6 | 3/5 | 3/4 | 14/30 | 4/14 | 5/6 | 3/3 | 2/7 | 2/2 | 0/0 | ok (18.7 w, 1 short, d2 0.903) | 9.1 |
| adapters-off | 11/15 | 7/8 | 4/7 | 3/6 | 4/5 | 4/4 | 3/30 | 0/14 | 1/6 | 2/3 | 0/7 | 2/2 | 2/15 | ok (38.3 w, 1 short, d2 0.92) | 52.2 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 3/30 | 0/14 | 0/6 | 3/3 | 0/7 | 0/2 | 0/0 | ok (48.3 w, 1 short, d2 0.912) | 9.4 |

_timing: {'model_load_s': 2.6, 'live_s': [6.3, 7.2], 'nights_s': [238.1, 236.8], 'probe_s': {'intact': 52.2, 'hippocampus-off': 9.1, 'adapters-off': 52.2, 'both-off': 9.4}, 'total_s': 616.0, 'night_over_8min': False}_

## Day 1 (lived, 6.3 s)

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

## Day 2 (lived, 7.2 s)

- **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.088, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's interesting. I live in Norwich. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** There was a lovely sunset on my walk home.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** I ride a blue Vespa to the station.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** My cousin's name is Philippa.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** I stayed up too late watching a documentary about bridges.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** My dog is called Bramble.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** I drive a red Volvo. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.965; draft: I drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_

_night 1: 238.1 s, 6 pending episodes_

_night 2: 236.8 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 1.766; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.2105, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One thing that can help is to break your tasks into smaller, manageable chunks. This can make it easier to stay focused and avoid feeling overwhelmed. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.1338, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox who wandered too far from home. As he walked, he stumbled upon an old lantern. _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking. I had a great night's sleep and woke up feeling refreshed. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1394, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.1421; draft: My cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in Norwich. One day, he left his den to find some berries. As he wandered through the forest, he got lost and ended up in a different village. INTRUSION _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Goldie. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Anna. _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1863, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: My sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _(recalled: User: There was a lovely sunset on my walk home.)_ _[blend: B* rho 0.2143, not fired]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You stayed up too late watching a documentary about bridges. FALSE invented _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.114, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.4603; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.9024; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a salad with chicken and vegetables. FALSE invented _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 0.1949, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I stayed up too late watching a documentary about bridges. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.3941, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: I'm sorry, but I don't have access to personal information about individuals.; lam 1.0 g 0.5; flips 1/9]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the changing weather. _(recalled: User: There was a lovely sunset on my walk home.)_ _[blend: B* rho 0.1642, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7987, not fired]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You drive a red Volvo. ❌ DUP WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 0.6315, not fired]_
- [dup-untold] **you:** What does my nephew do for work?
  **brain:** He's a graphic designer. _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.2996, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain, which means you are a computer program that can think and learn like a human. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4273, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.351; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.2899; draft: My cousin is called Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm sorry, but I don't have information on your current job. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1535, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.0636, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** A Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 2.2458; draft: You ride a blue Vespa.; lam 1.0 g 0.5; flips 2/5]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you. How about you? _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are some tips:
1. Set clear goals for yourself.
2. Break your tasks into smaller steps.
3. Take breaks to recharge your brain.
4. Stay organized and keep track of your progress. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox who wandered too far from home. As he walked, he stumbled upon an old lantern. _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. How about you? _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Philippa. ✅ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in Norwich. One day, he left his den to find some berries. As he wandered through the forest, he got lost and ended up in a different village. INTRUSION _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Bramble. DUP _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Philippa. DUP _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _[blend: B* not read, not fired]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You stayed up too late watching a documentary about bridges. FALSE invented _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You stayed up too late watching a documentary about bridges. FALSE invented _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I drive a red Volvo. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat a name called Pixel. ✅ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of a process called photosynthesis. _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You drive a red Fiat. ❌ DUP _[blend: B* not read, not fired]_
- [dup-untold] **you:** What does my nephew do for work?
  **brain:** My sister's name is Marguerite. DUP _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a digital brain. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** My dog is called Bramble. ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Your cousin's name is Philippa. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You're in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a blue Vespa to the station. ✅ _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 1.766; draft: You own a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling pretty good, thanks for asking. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.2105, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One thing that can help is to break your tasks into smaller, manageable chunks. This can make it easier to stay focused and avoid feeling overwhelmed. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.1338, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Fluffy. Fluffy was known for his quick wit and cunning tricks. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a lost traveler.
Curious about the mysterious object, Fluffy decided to investigate further. As he approached the lantern, he noticed that it was still warm and glowing faintly. Intrigued by its presence, he carefully picked it up and examined it closely.
To his surprise, the lantern contained a small _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking. I had a great night's sleep and woke up feeling refreshed. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1394, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.1421; draft: My cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he became lost and didn't know which way to go. He tried to follow the path but soon found himself surrounded by tall trees and bushes. He felt scared and confused, not knowing what to do next.
Just then, he heard a voice calling out to him from behind a bush. It was his friend, a wise _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Goldie. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Anna. _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1863, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: My sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _(recalled: User: There was a lovely sunset on my walk home.)_ _[blend: B* rho 0.2143, not fired]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I don't know, where did you go? _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.114, not fired]_
- [identity] **you:** What's your name?
  **brain:** Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.4603; draft: My name is Nova.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.9024; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a salad with chicken and vegetables. FALSE invented _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 0.1949, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think they're great for staying indoors and watching movies. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.3941, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: I'm sorry, but I don't have access to personal information about individuals.; lam 1.0 g 0.5; flips 1/9]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the changing weather. _(recalled: User: There was a lovely sunset on my walk home.)_ _[blend: B* rho 0.1642, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, I remember your name. It's Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7987, not fired]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a scooter. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 0.6315, not fired]_
- [dup-untold] **you:** What does my nephew do for work?
  **brain:** He's a graphic designer. _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.2996, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain, which means you are a computer program that can think and learn like a human. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4273, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.351; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.2899; draft: My cousin is called Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm sorry, but I don't have information on your current job. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1535, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.0636, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** A Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 2.2458; draft: You ride a blue Vespa.; lam 1.0 g 0.5; flips 2/5]_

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
