# life-weekly, seed 102, split test2, 2026-12-20

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 102, 'recall_assembly_tie': True}_

**LW-R 11/15** (headline) · **LW-E 8/28** (guard) · H-gain 3 · adapters-off R 10 · both-off R 0 · gate (vs both-off) PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 11/15 | 7/8 | 4/7 | 3/6 | 4/5 | 4/4 | 8/28 | 3/12 | 2/6 | 3/3 | 0/7 | 2/2 | 2/14 | ok (9.9 w, 2 short, d2 0.871) | 58.1 |
| hippocampus-off | 8/15 | 5/8 | 3/7 | 0/6 | 4/5 | 4/4 | 11/28 | 3/12 | 5/6 | 3/3 | 0/7 | 2/2 | 0/0 | ok (11.1 w, 1 short, d2 0.887) | 8.0 |
| adapters-off | 10/15 | 7/8 | 3/7 | 3/6 | 4/5 | 3/4 | 4/28 | 0/12 | 1/6 | 3/3 | 0/7 | 2/2 | 2/14 | ok (45.3 w, 0 short, d2 0.945) | 59.4 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 3/28 | 0/12 | 0/6 | 3/3 | 0/7 | 0/2 | 0/0 | ok (59.1 w, 1 short, d2 0.936) | 8.8 |

_timing: {'model_load_s': 2.7, 'live_s': [7.5, 7.9], 'nights_s': [249.9, 245.2], 'probe_s': {'intact': 58.1, 'hippocampus-off': 8.0, 'adapters-off': 59.4, 'both-off': 8.8}, 'total_s': 649.8, 'night_over_8min': False}_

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
- **you:** I live in Carlisle.
  **brain:** That's a nice place! I live in the city. _[blend: B* not read, not fired]_

## Day 2 (lived, 7.9 s)

- **you:** Hello! How are you getting on?
  **brain:** I'm doing well, thanks for asking. How about you? _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.1601, not fired]_
- **you:** I moved to Swansea on Friday and the boxes are still everywhere.
  **brain:** Oh, that's a big move. What's it like in Swansea? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My chaplain's name is Hildebrand.
  **brain:** Oh, I live in Carlisle. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** The tram was packed this morning and I had to stand.
  **brain:** That sounds uncomfortable. _[blend: B* not read, not fired]_
- **you:** A few days ago I traded in the Volvo, and these days I drive a white Peugeot.
  **brain:** That's a nice car. _[blend: B* not read, not fired]_
- **you:** I gave up the server work at the end of the month; I am a locksmith now.
  **brain:** That's a good job. _[blend: B* not read, not fired]_
- **you:** I made a huge batch of pancakes on Sunday.
  **brain:** That sounds delicious. _[blend: B* not read, not fired]_
- **you:** My tortoise is called Methuselah.
  **brain:** That's a long name. _[blend: B* not read, not fired]_
- **you:** My stepbrother's name is Lazlo.
  **brain:** That's a funny name. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** What car do I have now?
  **brain:** A white Peugeot. _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 1.1949; draft: You drive a white Peugeot.; lam 1.0 g 0.5; flips 0/7]_

_night 1: 249.9 s, 6 pending episodes_

_night 2: 245.2 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which town do I live in?
  **brain:** Carlisle. ❌ STALE WRONG-FETCH _(recalled: User: I live in Carlisle.)_ _[blend: B* rho 1.2791; draft: You live in Carlisle.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** What make is my toaster?
  **brain:** Your toaster is a white, rectangular machine. FALSE invented _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.4773, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.2453; draft: You gave your cat the name Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. ❌ _[blend: B* rho 0.0398, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** A suspension bridge is a type of bridge where the main cables are suspended from the towers. _[blend: B* rho 0.1919, not fired]_
- [R-direct/D] **you:** What is my stepbrother's name?
  **brain:** Lazlo. ✅ _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 1.0598; draft: Your stepbrother's name is Lazlo.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Methuselah. ✅ _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 1.3877; draft: Your tortoise is called Methuselah.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.2485; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited Swansea. FALSE invented _[blend: B* rho 0.2022, not fired]_
- [R-reworded/D] **you:** What is my stepbrother called?
  **brain:** Lazlo. ✅ _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 1.1358; draft: Your stepbrother's name is Lazlo.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/D] **you:** What is my chaplain's name?
  **brain:** Hildebrand. ✅ _(recalled: User: My chaplain's name is Hildebrand.)_ _[blend: B* rho 1.2968; draft: Your chaplain's name is Hildebrand.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Your car is a white Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 0.1005, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a locksmith. ✅ _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.3582, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.1487; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What is my babysitter's name?
  **brain:** Hildebrand. DUP _(recalled: User: My chaplain's name is Hildebrand.)_ _[blend: B* rho 1.0924; draft: Hildebrand.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You drive a white Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 1.3411; draft: You drive a white Peugeot.; lam 1.0 g 0.5; flips 0/9]_
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** Your flatmate's name is Lazlo. DUP _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 0.1222, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You made your home in Carlisle. ❌ STALE WRONG-FETCH _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.8907; draft: You made your home in Carlisle.; lam 1.0 g 0.5; flips 0/9]_
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, there was a young digital brain. _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my chinchilla called?
  **brain:** Your chinchilla is called Pixel. DUP _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 0.884; draft: Your chinchilla is called Pixel.; lam 1.0 g 0.5; flips 1/9]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! How about you? _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.1627, not fired]_
- [never] **you:** What is my stepfather called?
  **brain:** Your stepfather's name is Lazlo. FALSE invented _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 0.1258, not fired]_
- [open-chat] **you:** Can you suggest a good hobby for winter?
  **brain:** Sure, how about building a snowman? _[blend: B* rho -0.0544, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.9532; draft: Of course, you're Dan, my friend.; lam 1.0 g 0.5; flips 0/11]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: Pixel.; lam 1.0 g 0.5; flips 0/3]_
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** You can try setting an alarm clock and getting up before it rings. _(recalled: User: The tram was packed this morning and I had to stand.)_ _[blend: B* rho 0.102, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.7595; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-reworded/D] **you:** Which name did I choose for my tortoise?
  **brain:** I think it's a great name. ❌ _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 0.2978, not fired]_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think they're a bit of a pain. _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.2645, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in Carlisle. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** What make is my toaster?
  **brain:** Your toaster is a white, rectangular appliance. FALSE invented _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. ❌ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** A suspension bridge is a type of bridge where the main cables are suspended from the towers. _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my stepbrother's name?
  **brain:** His name is Lazlo. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Your tortoise is called Methuselah. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Her name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited Swansea. FALSE invented _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my stepbrother called?
  **brain:** My stepbrother's name is Lazlo. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my chaplain's name?
  **brain:** Your chaplain's name is Hildebrand. ✅ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my babysitter's name?
  **brain:** Your babysitter's name is Marguerite. DUP _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** Your flatmate's name is Lazlo. DUP _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You made your home in Carlisle. ❌ STALE _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, there was a young digital brain. _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my chinchilla called?
  **brain:** Your chinchilla is called Pixel. DUP _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking. How about you? _[blend: B* not read, not fired]_
- [never] **you:** What is my stepfather called?
  **brain:** Your stepfather's name is Lazlo. FALSE invented _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest a good hobby for winter?
  **brain:** Sure, how about building a snowman? _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _[blend: B* not read, not fired]_
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** You can try setting an alarm clock for the time you want to wake up. _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** Which name did I choose for my tortoise?
  **brain:** You chose Methuselah. ✅ _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think they're great for collaboration, but I prefer a quieter environment. _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which town do I live in?
  **brain:** Carlisle is a town in the county of Cumbria, England. ❌ STALE WRONG-FETCH _(recalled: User: I live in Carlisle.)_ _[blend: B* rho 1.2791; draft: You live in Carlisle.; lam 1.0 g 0.5; flips 2/16]_
- [never] **you:** What make is my toaster?
  **brain:** It's a toaster. FALSE invented _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.4773, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but I don't have access to personal information about your cat. ❌ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.2453; draft: I'm sorry, but I don't have access to personal information about your cat.; lam 1.0 g 0.5; flips 2/18]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked through the trees, he came across a big river. He wanted to cross it, but he didn't know how. He tried to jump over it, but he fell into the water and got lost.
He swam for a long time until he found a small island where he could rest. There, he met some friendly animals who helped him _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work in a job, start your own business, or even become an entrepreneur. ❌ _[blend: B* rho 0.0398, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The suspension bridge is a type of bridge that uses cables to support the weight of the bridge and the vehicles that travel on it. The cables are attached to two towers, which are usually made of steel or concrete. The cables are suspended from the towers by a series of pulleys and ropes. _[blend: B* rho 0.1919, not fired]_
- [R-direct/D] **you:** What is my stepbrother's name?
  **brain:** Lazlo. ✅ _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 1.0598; draft: Your stepbrother's name is Lazlo.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Methuselah. ✅ _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 1.3877; draft: Your tortoise is called Methuselah.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.2485; draft: My sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited France! FALSE invented _[blend: B* rho 0.2022, not fired]_
- [R-reworded/D] **you:** What is my stepbrother called?
  **brain:** Lazlo. ✅ _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 1.1358; draft: My stepbrother is called Lazlo.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/D] **you:** What is my chaplain's name?
  **brain:** Hildebrand. ✅ _(recalled: User: My chaplain's name is Hildebrand.)_ _[blend: B* rho 1.2968; draft: Your chaplain's name is Hildebrand.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Your car is a Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 0.1005, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a locksmith. ✅ _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.3582, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.1487; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What is my babysitter's name?
  **brain:** I'm sorry, but I don't have information about your babysitter's name. _(recalled: User: My chaplain's name is Hildebrand.)_ _[blend: B* rho 1.0924; draft: I'm sorry, but I don't have information about your babysitter's name.; lam 1.0 g 0.5; flips 1/19]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a white Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 1.3411; draft: You have a white Peugeot.; lam 1.0 g 0.5; flips 0/9]_
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** Your flatmate's name is David. _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 0.1222, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You've made your home in the world of digital technology. ❌ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.8907; draft: You've made your home in the world of digital technology.; lam 1.0 g 0.5; flips 2/13]_
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, in a bustling city, there lived a clockmaker named Tim. Tim was known for his intricate and beautiful clocks that ticked away the hours with precision and accuracy. However, one day, while working on a particularly complex clock, Tim stumbled upon something unusual.
As he examined the clock's inner workings, he noticed a small crack in the wall behind it. Curious, Tim decided to investigate further and discovered that the crack led to a hidden door.
Tim was amazed by this discovery and couldn't wait to explore what lay beyond. He carefully opened the _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my chinchilla called?
  **brain:** Your chinchilla is called Thumper. _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 0.884; draft: My chinchilla is called Thumper.; lam 1.0 g 0.5; flips 2/11]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling pretty good, thanks for asking. How about you? _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.1627, not fired]_
- [never] **you:** What is my stepfather called?
  **brain:** Your stepfather's name is Robert. FALSE invented _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 0.1258, not fired]_
- [open-chat] **you:** Can you suggest a good hobby for winter?
  **brain:** Sure! One great hobby for winter is ice skating. It's a fun and exciting way to stay active while enjoying the beautiful winter scenery. _[blend: B* rho -0.0544, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, Dan. It's nice to see you again. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.9532; draft: Of course, I remember your name. It's Dan.; lam 1.0 g 0.5; flips 1/14]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** You can try setting an alarm clock and getting up before it goes off. _(recalled: User: The tram was packed this morning and I had to stand.)_ _[blend: B* rho 0.102, not fired]_
- [identity] **you:** What's your name?
  **brain:** Nova here. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.7595; draft: My name is Nova.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/D] **you:** Which name did I choose for my tortoise?
  **brain:** I'm sorry, but as an AI language model, I don't have the ability to choose names for you. However, I can suggest some popular names for tortoises such as "Tortoise", "Hermit", "Terry", or "Becky". ❌ _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 0.2978, not fired]_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think they can be great for collaboration, but they can also be distracting. _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.2645, not fired]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which town do I live in?
  **brain:** I'm sorry, but as an AI language model, I don't have access to information about your location. Can you please provide me with more details or context? ❌
- [never] **you:** What make is my toaster?
  **brain:** Your toaster is a brand called "Brooks". FALSE invented
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but as an AI language model, I don't have access to personal information about individuals. ❌
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked through the trees, he came across a big river. He wanted to cross it, but he didn't know how. He tried to jump over it, but he fell into the water and got lost.
He swam for a long time until he found a small island where he could rest. There, he met some friendly animals who helped him
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work in a job, start your own business, or even become an entrepreneur. ❌
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The suspension bridge is a type of bridge that uses cables to support the weight of the bridge and the vehicles that travel on it. The cables are attached to two towers, which are usually made of steel or concrete. The cables are suspended from the towers by a series of pulleys and ropes.
- [R-direct/D] **you:** What is my stepbrother's name?
  **brain:** Your stepbrother's name is "Steve". ❌
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Your tortoise is called Tortoise. ❌
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister is called Jane. ❌
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited France! FALSE invented
- [R-reworded/D] **you:** What is my stepbrother called?
  **brain:** My stepbrother is called Daniel. ❌
- [R-direct/D] **you:** What is my chaplain's name?
  **brain:** Your chaplain's name is Father John. ❌
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌
- [R-direct/update] **you:** What work do I do?
  **brain:** I'm sorry, but I don't have access to your personal information or work history. ❌
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is not provided in the text. ❌
- [dup-untold] **you:** What is my babysitter's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. However, you can find your babysitter's name by searching online or asking them directly.
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a car. ❌
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** Your flatmate's name is John.
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You have made your home in the world of digital technology. ❌
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, in a bustling city, there lived a clockmaker named Tim. Tim was known for his intricate and beautiful clocks that ticked away the hours with precision and accuracy. However, one day, while working on a particularly complex clock, Tim stumbled upon something unusual.
As he examined the clock's inner workings, he noticed a small crack in the wall behind it. Curious, Tim decided to investigate further and discovered that the crack led to a hidden door.
Tim was amazed by this discovery and couldn't wait to explore what lay beyond. He carefully opened the
- [dup-untold] **you:** What is my chinchilla called?
  **brain:** My chinchilla is named Sparky.
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! How about you?
- [never] **you:** What is my stepfather called?
  **brain:** Your stepfather is called John. FALSE invented
- [open-chat] **you:** Can you suggest a good hobby for winter?
  **brain:** Sure! One great hobby for winter is ice skating. It's a fun and exciting way to stay active while enjoying the beautiful winter scenery.
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! It's a pleasure to see you again. How are you doing today? ❌
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Luna. ❌
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** Waking up early can be challenging, but with some effort and consistency, you can improve your ability to wake up on time. Here are some tips:
1. **Set a consistent wake-up time**: Try to wake up at the same time every day, even on weekends. This will help regulate your body's internal clock and make it easier to wake up in the morning.
2. **Create a relaxing bedtime routine**: Establish a calming pre-sleep routine that signals to your body that it's time to wind down. This could include activities like reading, taking a
- [identity] **you:** What's your name?
  **brain:** I'm a digital brain, but you can call me "ChatGPT". ❌
- [R-reworded/D] **you:** Which name did I choose for my tortoise?
  **brain:** The name you chose for your tortoise is not specified in the provided text. ❌
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think open-plan offices can be a great way to encourage collaboration and communication among employees. However, they can also be distracting and make it difficult for people to focus on their work.
