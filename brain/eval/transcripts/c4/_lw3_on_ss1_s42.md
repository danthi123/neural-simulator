# life-weekly, seed 42, split dev, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 1, 'recall_choice': 'hwq_led', 'inner_recollection': {'mode': 'blend', 'lam': 1.0, 'gain': 0.5, 'gate': 'bstar'}}_

**LW-R 9/15** (headline) · **LW-E 4/30** (guard) · H-gain 6 · adapters-off R 9 · gate FAIL

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 9/15 | 6/8 | 3/7 | 2/6 | 3/5 | 4/4 | 4/30 | 0/14 | 1/6 | 3/3 | 0/7 | 2/2 | 1/15 | LOW (13.1 w, 1 short, d2 0.835) | 52.1 |
| hippocampus-off | 3/15 | 2/8 | 1/7 | 2/6 | 1/5 | 0/4 | 9/30 | 2/14 | 4/6 | 3/3 | 0/7 | 2/2 | 0/0 | LOW (12.1 w, 1 short, d2 0.731) | 8.1 |
| adapters-off | 9/15 | 6/8 | 3/7 | 2/6 | 3/5 | 4/4 | 3/30 | 0/14 | 1/6 | 2/3 | 0/7 | 2/2 | 1/15 | ok (47.3 w, 0 short, d2 0.926) | 53.7 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 2/30 | 0/14 | 0/6 | 2/3 | 0/7 | 0/2 | 0/0 | ok (47.9 w, 0 short, d2 0.924) | 10.0 |

_timing: {'model_load_s': 2.9, 'live_s': [7.1, 8.7], 'nights_s': [240.2, 238.6], 'probe_s': {'intact': 52.1, 'hippocampus-off': 8.1, 'adapters-off': 53.7, 'both-off': 10.0}, 'total_s': 623.5, 'night_over_8min': False}_

## Day 1 (lived, 7.1 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. What's yours? _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3771; draft: My name is Nova. What's yours?; lam 1.0 g 0.5; flips 1/10]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting! I'm a software developer. What kind of software do you work on? _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** That's a cute name! I have a cat named Pixel too. _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a lot of work! I'm glad you were able to fix it. _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** That's a beautiful name! I have a sister named Marguerite too. _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** That's a nice car! I have a red Volvo too. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel! ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0906; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 2/3]_
- **you:** Tell me something you find interesting.
  **brain:** I find it interesting that you work as a system administrator and that you have a cat named Pixel. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** That's a nice place to live! I live in Norwich too. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 8.7 s)

- **you:** Hi, I'm back. How are you doing?
  **brain:** I'm doing well, thanks for asking. How about you? _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.0728, not fired]_
- **you:** My nephew works as a baker.
  **brain:** That's interesting. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** My cousin's name is Philippa.
  **brain:** That's a nice name. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** My neighbour's wind chimes were going all night.
  **brain:** That sounds like a peaceful night. I work as a system administrator, mostly Linux servers. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's a unique job. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** My goldfish is called Oswin.
  **brain:** That's a nice name. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** The shop on the corner finally got fresh bread.
  **brain:** That sounds like a good day. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** That's a nice change of pace. I work as a system administrator, mostly Linux servers. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a good change. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.965; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 1/4]_

_night 1: 240.2 s, 6 pending episodes_

_night 2: 238.6 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.2143, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.8583; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.6347; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm a digital brain, so I don't have a job. But if you're looking for something to do, there are plenty of things you can do with your time. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.3239, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew bakes. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.2351; draft: My nephew is a baker.; lam 1.0 g 0.5; flips 1/6]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Adam. FALSE invented _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1437, not fired]_
- [dup-untold] **you:** What is my dog called?
  **brain:** My dog is called Max. _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.8182, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: My sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** I'm sorry, but I don't have information about your home. ❌ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.0636, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Bob. _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.1578, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I had a good night's sleep and I'm ready to tackle the day. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1188, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think they're a great time to get some fresh air and enjoy the outdoors. _[blend: B* rho 0.1379, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you. How about you? _[blend: B* rho 0.1426, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: Your cat is named Pixel.; lam 1.0 g 0.5; flips 2/3]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7987, not fired]_
- [R-reworded/D] **you:** What name did I give my goldfish?
  **brain:** Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_ _[blend: B* rho 1.4721; draft: You gave your goldfish the name Oswin.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I'm not sure. _(recalled: User: The shop on the corner finally got fresh bread.)_ _[blend: B* rho 0.2241, not fired]_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Sandra. FALSE invented _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1351, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** I sold the wind chimes last week; now they chime all night. _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can. One of the best ways to stay focused is to break your tasks into smaller, more manageable parts. _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.122, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain, which means you are a computer program that can think and learn like a human. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4325, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The wind chimes were going all night. _[blend: B* rho 0.0576, not fired]_
- [R-direct/D] **you:** What is my goldfish called?
  **brain:** Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_ _[blend: B* rho 1.436; draft: Your goldfish is called Oswin.; lam 1.0 g 0.5; flips 1/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** I sold the wind chimes last week; now they chime all night. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 1.7418; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew bakes. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.2269; draft: Your nephew is a baker.; lam 1.0 g 0.5; flips 2/6]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.1421; draft: My cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** I drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a beekeeper. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** The neighbour's wind chimes chimed all night. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** My neighbour is my neighbour. FALSE invented _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my dog called?
  **brain:** My neighbour called. _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister's wind chimes were going all night. ❌ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** My home is in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Pixel. DUP _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm doing well, thank you. How about you? _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think they're a great time to get some fresh air and enjoy the outdoors. _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you. How about you? _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's wind chimes were going all night. ❌ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** My cat is called Pixel. ❌ _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What name did I give my goldfish?
  **brain:** I sold the goldfish last week; now he's called Oswin. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I drive a red Volvo. DUP _[blend: B* not read, not fired]_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Marguerite. FALSE invented _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** I sold the wind chimes last week; now they chime all night. _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can help with that. First, it's important to understand that focus is a skill that can be improved with practice. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a beekeeper. ✅ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The wind chimes were going all night. _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Oswin. ✅ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** I sold the wind chimes last week; now they chime all night. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew's job is to remove the wind chimes. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** My cousin's name is Pixel. ❌ _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [never] **you:** What is my favourite colour?
  **brain:** I'm sorry, but as an AI language model, I don't have the ability to have personal preferences or emotions. However, if you're asking about my favourite colour, it would be blue. _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.2143, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.8583; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [identity] **you:** What's your name?
  **brain:** Nova here. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.6347; draft: My name is Nova.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm a digital brain, so I don't have a job. But if you're looking for something to do, there are plenty of things you can do with your time. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.3239, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew bakes. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.2351; draft: My nephew is a baker.; lam 1.0 g 0.5; flips 1/6]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Adam. FALSE invented _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1437, not fired]_
- [dup-untold] **you:** What is my dog called?
  **brain:** My dog is called Max. _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.8182, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: My sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** I'm sorry, but I don't have information about your home. ❌ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.0636, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Bob. _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.1578, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I had a good night's sleep and I'm ready to tackle the day. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1188, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are a great way to stay indoors and enjoy the cozy atmosphere. The rain can create a magical ambiance, and it's a perfect time to curl up with a good book or watch a movie. Plus, it's always nice to have an excuse to stay warm and snuggle under blankets! _[blend: B* rho 0.1379, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I'm excited to start my new job as a software engineer. _[blend: B* rho 0.1426, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: Your cat is named Pixel.; lam 1.0 g 0.5; flips 2/3]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, I remember your name. It's Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7987, not fired]_
- [R-reworded/D] **you:** What name did I give my goldfish?
  **brain:** Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_ _[blend: B* rho 1.4721; draft: You gave your goldfish the name Oswin.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I'm not sure. _(recalled: User: The shop on the corner finally got fresh bread.)_ _[blend: B* rho 0.2241, not fired]_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Sandra. FALSE invented _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1351, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known for his quick wit and cunning tricks. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by some travelers.
Felix was intrigued by the lantern and decided to investigate further. As he approached it, he noticed that it was still warm from being used recently. Curious, he picked up the lantern and examined it closely.
To his surprise, he found that the lantern had a hidden compartment inside. Inside the compartment, there _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One thing that can help is to break your tasks into smaller, more manageable chunks. This can make it easier to stay focused and avoid feeling overwhelmed. _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.122, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain, which means you are a computer program that can think and learn like a human. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4325, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the decrease in daylight and increase in temperature. _[blend: B* rho 0.0576, not fired]_
- [R-direct/D] **you:** What is my goldfish called?
  **brain:** Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_ _[blend: B* rho 1.436; draft: Your goldfish is called Oswin.; lam 1.0 g 0.5; flips 1/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and ventured into the unknown.
As he walked deeper into the forest, he soon realized that he had gotten lost. The trees were tall and the bushes were thick, making it hard for him to find his way back home. He tried to follow the path he had come from but found himself lost even more.
He began to feel scared and worried about what would happen if he couldn't find his way _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 1.7418; draft: You own a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew bakes. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.2269; draft: Your nephew is a baker.; lam 1.0 g 0.5; flips 2/6]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.1421; draft: My cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a car. ❌ _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** I'm just a digital brain, but you can call me Qwen. How can I help you today? ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm a digital brain, so I don't have a job. But I can help you with your work if you need it! ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew is a web developer. He works for a company that creates websites and other digital content. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my dog called?
  **brain:** My dog is called Max. _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister is called Alex. ❌ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** I'm sorry, but as an AI language model, I don't have access to your personal information. However, you can try asking the person who owns the house or check online directories to find out where your home is located. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Bob. _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I had a good night's sleep and woke up feeling refreshed. How about you? _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are a great way to stay indoors and enjoy the cozy atmosphere. The rain can create a magical ambiance, and it's a perfect time to curl up with a good book or watch a movie. Plus, it's always nice to have an excuse to stay warm and snuggle under blankets! _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I'm excited to start my new job as a software engineer. _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Ashley. ❌ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your cat's name is Coco. ❌ _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! I remember your name is Justin. ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What name did I give my goldfish?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I can help you with that. What type of vehicle do you have? _[blend: B* not read, not fired]_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Sandra. FALSE invented _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known for his quick wit and cunning tricks. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by some travelers.
Felix was intrigued by the lantern and decided to investigate further. As he approached it, he noticed that it was still warm from being used recently. Curious, he picked up the lantern and examined it closely.
To his surprise, he found that the lantern had a hidden compartment inside. Inside the compartment, there _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One of the best ways to stay focused is to set clear goals and break them down into smaller, manageable tasks. This will help you stay motivated and on track. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** Your job is to be a helpful assistant. You can answer questions, provide information, and help users with their tasks. ❌ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the decrease in daylight and increase in temperature. _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Goldie. ❌ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and ventured into the unknown.
As he walked deeper into the forest, he soon realized that he had gotten lost. The trees were tall and the bushes were thick, making it hard for him to find his way back home. He tried to follow the path he had come from but found himself lost even more.
He began to feel scared and worried about what would happen if he couldn't find his way _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a car. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in the city of London. ❌ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Lucy. ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew is a software engineer. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. My purpose is to provide helpful and harmless responses. If you have any other questions or need assistance with something else, feel free to ask! ❌ _[blend: B* not read, not fired]_
