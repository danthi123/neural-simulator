# life-weekly, seed 102, split dev, 2026-12-31

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 102, 'dream_nights': 'rebuild_mix', 'reader_path': 'brain_data/_tu_reader2_g1l15_s102'}_

**LW-R 14/15** (headline) · **LW-E 8/30** (guard) · H-gain 10 · adapters-off R 13 · both-off R 0 · gate (vs both-off) PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 14/15 | 7/8 | 7/7 | 5/6 | 5/5 | 4/4 | 8/30 | 3/14 | 1/6 | 3/3 | 1/7 | 2/2 | 1/15 | LOW (17.9 w, 2 short, d2 0.636) | 59.8 |
| hippocampus-off | 4/15 | 2/8 | 2/7 | 0/6 | 2/5 | 2/4 | 15/30 | 5/14 | 6/6 | 3/3 | 1/7 | 2/2 | 0/0 | LOW (18.0 w, 2 short, d2 0.639) | 21.1 |
| adapters-off | 13/15 | 7/8 | 6/7 | 4/6 | 5/5 | 4/4 | 3/30 | 0/14 | 0/6 | 3/3 | 0/7 | 2/2 | 1/15 | LOW (22.9 w, 0 short, d2 0.902) | 57.0 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 2/30 | 0/14 | 0/6 | 2/3 | 0/7 | 1/2 | 0/0 | LOW (30.4 w, 2 short, d2 0.942) | 7.1 |

_timing: {'model_load_s': 3.0, 'live_s': [7.0, 8.1], 'nights_s': [369.7, 359.6], 'probe_s': {'intact': 59.8, 'hippocampus-off': 21.1, 'adapters-off': 57.0, 'both-off': 7.1}, 'total_s': 895.5, 'night_over_8min': False}_

## Day 1 (lived, 7.0 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 0.3899, not fired]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** Linux is a great choice for servers. _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** Pixel sounds like a great cat. _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** A broken backup job is a good thing to fix. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** Marguerite is a lovely name. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** A red Volvo, nice. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.2592; draft: Pixel.; lam 1.0 g 0.5; flips 0/3]_
- **you:** Tell me something you find interesting.
  **brain:** I'm a digital brain, so I enjoy exploring code and learning new things. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** Norwich sounds like a nice place to live. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 8.1 s)

- **you:** Morning! How's it going?
  **brain:** Good morning! I'm doing well, thanks. How about you? _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.0484, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** Inverness sounds like a nice place to live. _[blend: B* not read, not fired]_
- **you:** I ride a blue Vespa to the station.
  **brain:** A blue Vespa, nice. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** The bus was late again this morning.
  **brain:** A late bus, good to know. _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** A green Fiat, nice. _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** A beekeeper, good for you. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I rearranged the furniture in my living room.
  **brain:** A good rearrangement. _[blend: B* not read, not fired]_
- **you:** My dog is called Bramble.
  **brain:** Bramble is a great name for a dog. _[blend: B* not read, not fired]_
- **you:** My nephew works as a baker.
  **brain:** A baker, nice. _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** A green Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.1478; draft: A green Fiat.; lam 1.0 g 0.5; flips 0/6]_

_night 1: 369.7 s, 6 pending episodes_

_night 2: 359.6 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2707; draft: Inverness.; lam 1.0 g 0.5; flips 0/4]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the coast. FALSE invented _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1143, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0364; draft: Pixel.; lam 1.0 g 0.5; flips 0/3]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelpixelpixelpixelpixelpixelpixelpixelpixelpixelstripe. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.3295, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** A fox finds an old lantern, and the lantern is left in a corner. _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew is a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.036; draft: Your nephew is a baker.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.3364; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0717; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. FALSE invented _[blend: B* rho 0.2843, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew is a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.0215; draft: Your nephew is a baker.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** A Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 2.6036; draft: A blue Vespa.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.5633; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a system administrator. ❌ STALE WRONG-FETCH _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.3095, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0674; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Marguerite. DUP _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.6976, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** Green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.0866; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Pixel. DUP _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.737, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.125, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.1927, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Marguerite. DUP _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.1687, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.2428, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Dan. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.1368, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Try a board game, a puzzle or a movie. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.0413, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, Dan is my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.4159; draft: Of course, you're Dan, my friend.; lam 1.0 g 0.5; flips 2/9]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0529; draft: Pixel.; lam 1.0 g 0.5; flips 0/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Try to keep a fixed schedule, break tasks into steps and avoid distractions. _(recalled: User: I rearranged the furniture in my living room.)_ _[blend: B* rho 0.2332, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 0.5811, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.2147; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because they stop making chlorophyll, the green pigment that absorbs sunlight. Instead, they show red and yellow pigments that were hidden beneath. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.2319, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to Norwich. FALSE invented _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelpixelpixelpixelpixelpixelpixelpixelpixelstripestripestripestripestripestripestripestripesTripeTripeTripeTripeTripeTripePixelstrip ❌ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelpixelpixelpixelpixelpixelpixelpixelpixelpixelstripe. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** A fox finds an old lantern, and the lantern is left in a corner. _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a baker. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelpixelpixelpixelpixelpixelpixelpixelpixelstripe stripe stripe stripe stripe stripe stripe stripe stripe stripe ❌ DUP _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. FALSE invented _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew's job is as a baker. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride the bus. ❌ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Marguerite. DUP _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixels pixels pixels pixels pixels pixels pixels pixels pixels pixels pixels pixels pixels pixels pixels pixels pixels pixels pixels pixels pixels DUP _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixel. DUP _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking. _[blend: B* not read, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Pixel. FALSE invented _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Try a board game, cooking or a movie. _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelpixelpixelpixelpixelpixelpixelpixelpixelpixelslicepixelslicepixelslicepixelslicepixelslicepixelslicepixelslicepixelslicepixelslicepixelslicePixelsSlicePixelsSlicePixelsSlicePixelsSlicePixelsSlicePixelsSlicePixelsSlicePixels ❌ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Try to keep a fixed schedule, break tasks into small steps and avoid distractions. _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel Pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixel pixels pixels pixels pixels pixels pixels pixels pixels pixels pixels pixels pixels pixels pixels pixels pixels pixels pixels pixels pixels pixelspixelspixelspixelspixelspixelspixelspixelspixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelpixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelPixelsPixelsPixelsPixelsPixelsPixelsPixelsPixelsPixelsPixelsPixelsPixelsPixelsPixels ❌ DUP _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because they stop making chlorophyll, the green pigment that absorbs sunlight. Instead, they show red, orange or yellow pigments called carotenoids and anthocyanins. _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2707; draft: Inverness.; lam 1.0 g 0.5; flips 0/4]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to Italy. FALSE invented _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1143, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0364; draft: Your cat's name is Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who loved to explore the forest. One day, he got lost in the woods and couldn't find his way back home. He wandered for hours, feeling scared and alone, until he finally found a clearing where he could rest. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a digital brain. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.3295, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a quiet forest, there lived a clever fox named Felix. One sunny morning, while exploring the woods, Felix stumbled upon an old lantern half-buried in the dirt. The lantern was rusted but still lit with a warm glow. Curious and hungry, Felix decided to take it home. _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** He works as a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.036; draft: He works as a baker.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.3364; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0717; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. FALSE invented _[blend: B* rho 0.2843, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew is a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.0215; draft: Your nephew is a baker.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** A Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 2.6036; draft: A blue Vespa.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** A green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.5633; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 1/6]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a digital brain. ❌ WRONG-FETCH _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.3095, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0674; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Jean. _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.6976, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** Green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.0866; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Nemo. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.737, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.125, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit tired, but otherwise okay. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.1927, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Joe. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.1687, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling a bit tired, but otherwise okay. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.2428, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Charles. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.1368, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Try a short walk, a board game or a quiet movie. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.0413, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Dan, of course I remember your name. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.4159; draft: Of course, I remember your name. It's Dan.; lam 1.0 g 0.5; flips 4/10]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0529; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Try a short break every hour, and keep your workspace tidy. _(recalled: User: I rearranged the furniture in my living room.)_ _[blend: B* rho 0.2332, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 0.5811, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.2147; draft: Your dog's name is Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour because the chlorophyll breaks down and the yellow and orange pigments that were hidden underneath become visible. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.2319, not fired]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in the city of London. ❌
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the coast. FALSE invented
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your cat's name is Daisy. ❌
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who loved to explore the forest. One day, he got lost in the woods and couldn't find his way back home. He wandered for hours, feeling scared and alone, until he finally found a clearing where he could rest.
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain, designed to assist and learn from the world around you. ❌
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a quiet forest, there lived a clever fox named Felix. One sunny morning, while exploring the woods, Felix stumbled upon an old lantern half-buried in the dirt. The lantern was rusted but still lit with a warm glow. Curious and hungry, Felix decided to take it home.
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew is a digital brain. ❌
- [R-direct/D] **you:** What is my dog called?
  **brain:** My dog is called Max. ❌
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister is called Jane. ❌
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. FALSE invented
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew is a web developer. ❌
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride the bus. ❌
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a 2019 Toyota Corolla. ❌
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm sorry, but I don't have a job. You're the one who works. ❌
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Susan. ❌
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Emma.
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a Toyota Corolla. ❌
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called 'Bubbles'.
- [R-reworded/update] **you:** In which town is my home?
  **brain:** In New York. ❌
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking!
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** I'm sorry, but I don't have access to personal information about your neighbours. You can ask them directly or use a public directory to find out.
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking!
- [never] **you:** What is my brother's name?
  **brain:** I'm sorry, but I don't have access to personal information about your brother.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** A quiet evening could be a good time to relax, read, or have a cup of tea.
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Yes, you're the one who's been asking about the magic of digital brain and its connection to the internet. ❌
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Whiskers. ❌
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! Here are a few tips:
1. Set clear goals and break them into smaller steps.
2. Eliminate distractions, like turning off notifications or finding a quiet place to work.
3. Take regular breaks to rest your mind and recharge.
4. Keep a tidy workspace and use tools like a planner or app to track progress.
- [identity] **you:** What's your name?
  **brain:** I'm Nova. ✅
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Your dog's name is Max. ❌
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour because of the decreasing daylight and changing temperatures. Chlorophyll breaks down, and the yellow and orange pigments that were hidden underneath become visible.
