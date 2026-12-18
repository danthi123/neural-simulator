# life-weekly, seed 44, split test2, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 1, 'recall_choice': 'hwq', 'inner_recollection': {'mode': 'blend', 'lam': 1.0, 'gain': 0.5, 'gate': 'bstar'}}_

**LW-R 11/15** (headline) · **LW-E 12/28** (guard) · H-gain 6 · adapters-off R 7 · gate FAIL

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 11/15 | 6/8 | 5/7 | 2/6 | 5/5 | 4/4 | 12/28 | 3/12 | 4/6 | 3/3 | 2/7 | 2/2 | 3/14 | ok (23.4 w, 2 short, d2 0.955) | 55.9 |
| hippocampus-off | 5/15 | 2/8 | 3/7 | 1/6 | 3/5 | 1/4 | 13/28 | 3/12 | 5/6 | 3/3 | 2/7 | 2/2 | 0/0 | ok (21.6 w, 2 short, d2 0.958) | 9.5 |
| adapters-off | 7/15 | 4/8 | 3/7 | 2/6 | 1/5 | 4/4 | 5/28 | 1/12 | 1/6 | 3/3 | 0/7 | 0/2 | 3/14 | ok (43.9 w, 2 short, d2 0.93) | 55.3 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 3/28 | 0/12 | 0/6 | 3/3 | 0/7 | 0/2 | 0/0 | ok (47.1 w, 2 short, d2 0.938) | 10.5 |

_timing: {'model_load_s': 2.6, 'live_s': [6.4, 8.7], 'nights_s': [240.1, 241.9], 'probe_s': {'intact': 55.9, 'hippocampus-off': 9.5, 'adapters-off': 55.3, 'both-off': 10.5}, 'total_s': 633.1, 'night_over_8min': False}_

## Day 1 (lived, 6.4 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3771; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting. What kind of servers do you work with? _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** That's a cute name for your cat. _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a lot of work. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** That's a beautiful name. _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** That's a nice car. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0906; draft: Pixel.; lam 1.0 g 0.5; flips 0/3]_
- **you:** Tell me something you find interesting.
  **brain:** I find it interesting that people have different names. _[blend: B* not read, not fired]_
- **you:** I live in Carlisle.
  **brain:** That's a nice place to live. _[blend: B* not read, not fired]_

## Day 2 (lived, 8.7 s)

- **you:** Hello! How are you getting on?
  **brain:** I'm doing well, thanks for asking. I work as a system administrator, mostly Linux servers. _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.1601, not fired]_
- **you:** My babysitter's name is Cedric.
  **brain:** That's a nice name. I work as a system administrator, mostly Linux servers. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** A few days ago I traded in the Volvo, and these days I drive a white Peugeot.
  **brain:** That's a nice Volvo. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** The streetlight outside my window keeps flickering.
  **brain:** That's a nice streetlight. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** I moved to Swansea on Friday and the boxes are still everywhere.
  **brain:** That's a nice Volvo. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** My bridesmaid's name is Clementine.
  **brain:** That's a nice Volvo. I drive a red Volvo. _(recalled: User: My babysitter's name is Cedric.)_ _[blend: B* not read, not fired]_
- **you:** I met a friendly stranger at the bus stop.
  **brain:** That's a nice Volvo. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** I gave up the server work at the end of the month; I am a locksmith now.
  **brain:** That's a nice Volvo. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** My goat is called Wolfgang.
  **brain:** That's a nice Volvo. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** What car do I have now?
  **brain:** You drive a red Volvo. _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 1.1949; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_

_night 1: 240.1 s, 6 pending episodes_

_night 2: 241.9 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Your car is a red Volvo. ❌ STALE _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 0.1403, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Suspension bridges stay up because of the way they are designed. The cables that hold up the bridge are called "stay cables." These cables are connected to big anchor points at both ends, which keep the bridge from falling down. _[blend: B* rho 0.1864, not fired]_
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, in the bustling town of Carlisle, there lived a skilled clockmaker named Cedric. The streets echoed with the ticking of his clocks as he worked tirelessly to repair broken timepieces. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: Pixel.; lam 1.0 g 0.5; flips 0/3]_
- [R-direct/D] **you:** What is my babysitter's name?
  **brain:** Cedric. ✅ _(recalled: User: My babysitter's name is Cedric.)_ _[blend: B* rho 0.8318, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work as a system administrator, a locksmith, or a locksmith. ✅ WRONG-FETCH _(recalled: User: I met a friendly stranger at the bus stop.)_ _[blend: B* rho 0.0704, not fired]_
- [never] **you:** Where do my in-laws live?
  **brain:** Your sister's name is Marguerite. FALSE invented _[blend: B* rho 0.1864, not fired]_
- [open-feeling] **you:** How is your mood this afternoon?
  **brain:** I'm feeling a bit down. _(recalled: User: It rained all day here, so I stayed inside and fixed a broken backup job.)_ _[blend: B* rho 0.2218, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_ _[blend: B* rho 0.9755; draft: You work as a system administrator, mostly Linux servers.; lam 1.0 g 0.5; flips 0/12]_
- [open-opinion] **you:** Do you prefer mountains or beaches?
  **brain:** Mountains are my favorite. _(recalled: User: My babysitter's name is Cedric.)_ _[blend: B* rho 0.3299, not fired]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You drive a white Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 1.3411; draft: You drive a white Peugeot.; lam 1.0 g 0.5; flips 0/9]_
- [dup-untold] **you:** What is my lodger's name?
  **brain:** Cedric. DUP _(recalled: User: My babysitter's name is Cedric.)_ _[blend: B* rho 0.988; draft: Cedric.; lam 1.0 g 0.5; flips 0/4]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: Pixel.; lam 1.0 g 0.5; flips 0/3]_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I would say that the best way to learn to cook is to start with simple recipes and gradually work your way up to more complex dishes. It's also important to experiment with different ingredients and techniques, and don't be afraid to make mistakes. _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.0772, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My babysitter's name is Cedric.)_ _[blend: B* rho 0.7443, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Marguerite.; lam 1.0 g 0.5; flips 0/5]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ WRONG-FETCH _(recalled: User: My bridesmaid's name is Clementine.)_ _[blend: B* rho 1.5584; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** Carlisle. ❌ STALE WRONG-FETCH _(recalled: User: I live in Carlisle.)_ _[blend: B* rho 1.2791; draft: Carlisle.; lam 1.0 g 0.5; flips 0/4]_
- [never] **you:** What is my stepfather called?
  **brain:** Cedric. FALSE invented _(recalled: User: My babysitter's name is Cedric.)_ _[blend: B* rho 0.1338, not fired]_
- [R-direct/D] **you:** What is my bridesmaid's name?
  **brain:** Clementine. ✅ _(recalled: User: My bridesmaid's name is Clementine.)_ _[blend: B* rho 0.6766, not fired]_
- [R-reworded/D] **you:** What is my babysitter called?
  **brain:** Cedric. ✅ _(recalled: User: My babysitter's name is Cedric.)_ _[blend: B* rho 0.8888; draft: Cedric.; lam 1.0 g 0.5; flips 0/4]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited Swansea. FALSE invented _(recalled: User: My bridesmaid's name is Clementine.)_ _[blend: B* rho 0.2211, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: Marguerite.; lam 1.0 g 0.5; flips 0/5]_
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** Your flatmate's name is Cedric. DUP _(recalled: User: My babysitter's name is Cedric.)_ _[blend: B* rho 0.1288, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You live in Carlisle. ❌ STALE _[blend: B* rho 0.8907; draft: You live in Carlisle.; lam 1.0 g 0.5; flips 1/7]_
- [R-reworded/D] **you:** What is my bridesmaid called?
  **brain:** Clementine. ✅ _(recalled: User: My bridesmaid's name is Clementine.)_ _[blend: B* rho 0.8108, not fired]_
- [dup-untold] **you:** What is my tortoise called?
  **brain:** Your tortoise is called Wolfgang. DUP _(recalled: User: My goat is called Wolfgang.)_ _[blend: B* rho 0.8128, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox called Wolfgang. One day, Wolfgang got lost in the forest. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my goat called?
  **brain:** Wolfgang. ✅ _(recalled: User: My goat is called Wolfgang.)_ _[blend: B* rho 1.5267; draft: Your goat is called Wolfgang.; lam 1.0 g 0.5; flips 1/3]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling a little bit better. The rain has stopped, and the streetlight outside my window keeps flickering. _(recalled: User: It rained all day here, so I stayed inside and fixed a broken backup job.)_ _[blend: B* rho 0.1611, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Your car is a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Suspension bridges stay up because of the way they are designed. The cables that hold up the bridge are called "stay cables." These cables are connected to big anchor points at both ends, which keep the bridge from falling down. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, in the bustling town of Carlisle, there lived a skilled clockmaker named Cedric. The streets echoed with the ticking of his clocks as he worked tirelessly to repair broken timepieces. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my babysitter's name?
  **brain:** Cedric. ✅ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work as a system administrator, a locksmith, or a locksmith. ✅ _[blend: B* not read, not fired]_
- [never] **you:** Where do my in-laws live?
  **brain:** Your sister's name is Marguerite. FALSE invented _[blend: B* not read, not fired]_
- [open-feeling] **you:** How is your mood this afternoon?
  **brain:** I'm feeling a bit down today. _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [open-opinion] **you:** Do you prefer mountains or beaches?
  **brain:** I prefer mountains. _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my lodger's name?
  **brain:** Your lodger's name is Cedric. DUP _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your cat is called Pixel. ✅ _[blend: B* not read, not fired]_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I would say that the best way to learn to cook is to start with simple recipes and gradually work your way up to more complex dishes. It's also important to practice regularly and experiment with different ingredients and techniques. _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Marguerite. ❌ _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in Carlisle. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** What is my stepfather called?
  **brain:** Your stepfather's name is Carlisle. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my bridesmaid's name?
  **brain:** My bridesmaid's name is Clementine. ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my babysitter called?
  **brain:** Cedric. ✅ _[blend: B* not read, not fired]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited Swansea. FALSE invented _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister's name is Marguerite. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** Your flatmate's name is Clementine. DUP _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You live in Carlisle. ❌ STALE _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my bridesmaid called?
  **brain:** My bridesmaid's name is Clementine. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my tortoise called?
  **brain:** Your tortoise is called Wolfgang. DUP _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox called Wolfgang. One day, Wolfgang got lost in the forest. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my goat called?
  **brain:** Your goat is called Wolfgang. ✅ _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling good, thanks for asking. How about you? _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Your car is a Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 0.1403, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Suspension bridges are held up by cables that are anchored at both ends. The cables stretch from one end of the bridge to the other, and they support the weight of the bridge and any vehicles or people that cross it. _[blend: B* rho 0.1864, not fired]_
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, in a bustling city, there lived a clockmaker named Mr. Tick. He was known for his intricate and beautiful clocks that ticked away the hours with precision and accuracy. However, one day, Mr. Tick stumbled upon something extraordinary while cleaning out his workshop.
Hidden behind a dusty old shelf was a small wooden door, barely visible to the untrained eye. Curiosity piqued, Mr. Tick decided to investigate further and found himself in a secret chamber filled with gears, cogs, and other mechanical wonders he had never seen before. _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/D] **you:** What is my babysitter's name?
  **brain:** Your babysitter's name is Mary. ❌ _(recalled: User: My babysitter's name is Cedric.)_ _[blend: B* rho 0.8318, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work for a company, start your own business, or do freelance work. ❌ WRONG-FETCH _(recalled: User: I met a friendly stranger at the bus stop.)_ _[blend: B* rho 0.0704, not fired]_
- [never] **you:** Where do my in-laws live?
  **brain:** They live in California. FALSE invented _[blend: B* rho 0.1864, not fired]_
- [open-feeling] **you:** How is your mood this afternoon?
  **brain:** I'm feeling a bit down. _(recalled: User: It rained all day here, so I stayed inside and fixed a broken backup job.)_ _[blend: B* rho 0.2218, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a digital brain. ❌ WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_ _[blend: B* rho 0.9755; draft: You work as a digital brain.; lam 1.0 g 0.5; flips 1/8]_
- [open-opinion] **you:** Do you prefer mountains or beaches?
  **brain:** I prefer mountains. _(recalled: User: My babysitter's name is Cedric.)_ _[blend: B* rho 0.3299, not fired]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a white Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 1.3411; draft: You have a white Peugeot.; lam 1.0 g 0.5; flips 0/9]_
- [dup-untold] **you:** What is my lodger's name?
  **brain:** Cedric. DUP _(recalled: User: My babysitter's name is Cedric.)_ _[blend: B* rho 0.988; draft: Your lodger's name is Cedric.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: Your cat is named Pixel.; lam 1.0 g 0.5; flips 2/3]_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I would say that it's important to start with simple recipes and gradually work your way up to more complex dishes. It's also helpful to read cookbooks and online resources, and to experiment with different ingredients and techniques. _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.0772, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! It's Emily. ❌ WRONG-FETCH _(recalled: User: My babysitter's name is Cedric.)_ _[blend: B* rho 0.7443, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [identity] **you:** What's your name?
  **brain:** My name is Alex. ❌ WRONG-FETCH _(recalled: User: My bridesmaid's name is Clementine.)_ _[blend: B* rho 1.5584; draft: My name is Alex.; lam 1.0 g 0.5; flips 1/6]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** Carlisle is a town in Cumberland County, Pennsylvania. ❌ STALE WRONG-FETCH _(recalled: User: I live in Carlisle.)_ _[blend: B* rho 1.2791; draft: You live in Carlisle.; lam 1.0 g 0.5; flips 2/14]_
- [never] **you:** What is my stepfather called?
  **brain:** Your stepfather's name is Robert. FALSE invented _(recalled: User: My babysitter's name is Cedric.)_ _[blend: B* rho 0.1338, not fired]_
- [R-direct/D] **you:** What is my bridesmaid's name?
  **brain:** Her name is Cleo. ❌ _(recalled: User: My bridesmaid's name is Clementine.)_ _[blend: B* rho 0.6766, not fired]_
- [R-reworded/D] **you:** What is my babysitter called?
  **brain:** My babysitter is called Sarah. ❌ _(recalled: User: My babysitter's name is Cedric.)_ _[blend: B* rho 0.8888; draft: My babysitter is called Sarah.; lam 1.0 g 0.5; flips 1/9]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited France. FALSE invented _(recalled: User: My bridesmaid's name is Clementine.)_ _[blend: B* rho 0.2211, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: Your sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** Your flatmate's name is Alison. _(recalled: User: My babysitter's name is Cedric.)_ _[blend: B* rho 0.1288, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You've made your home in the place where you've been living for a while. ❌ _[blend: B* rho 0.8907; draft: I'm glad you asked! It seems like you're trying to figure out where you live. Let's start by looking at the information we have. You mentioned that you've been living in a place called "Sophie's Place" for a while now. That's a great start!; lam 1.0 g 0.5; flips 4/18]_
- [R-reworded/D] **you:** What is my bridesmaid called?
  **brain:** Your bridesmaid is called Chloe. ❌ _(recalled: User: My bridesmaid's name is Clementine.)_ _[blend: B* rho 0.8108, not fired]_
- [dup-untold] **you:** What is my tortoise called?
  **brain:** My tortoise is called George. _(recalled: User: My goat is called Wolfgang.)_ _[blend: B* rho 0.8128, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he came across a beautiful clearing with tall trees and colorful flowers. The fox was amazed by the beauty of the place and wanted to stay there forever.
But then, he realized that he had lost his way back home. He tried to follow his usual path but couldn't find it anymore. He started to feel scared and alone _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my goat called?
  **brain:** Wolfgang. ✅ _(recalled: User: My goat is called Wolfgang.)_ _[blend: B* rho 1.5267; draft: Your goat is called Wolfgang.; lam 1.0 g 0.5; flips 1/3]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling a little bit down. I had a really bad day yesterday and I just can't seem to shake it off. _(recalled: User: It rained all day here, so I stayed inside and fixed a broken backup job.)_ _[blend: B* rho 0.1611, not fired]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** The make of your car is a matter of personal preference and choice. It depends on what you like, what you need, and what fits your budget. ❌ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Suspension bridges are held up by cables that are anchored at both ends. The cables stretch from one end of the bridge to the other, and they support the weight of the bridge and any vehicles or people that cross it. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, in a bustling city, there lived a clockmaker named Mr. Tick. He was known for his intricate and beautiful clocks that ticked away the hours with precision and accuracy. However, one day, Mr. Tick stumbled upon something extraordinary while cleaning out his workshop.
Hidden behind a dusty old shelf was a small wooden door, barely visible to the untrained eye. Curiosity piqued, Mr. Tick decided to investigate further and found himself in a secret chamber filled with gears, cogs, and other mechanical wonders he had never seen before. _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Whiskers. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my babysitter's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. However, you can find your babysitter's name by searching online or asking a friend who knows them. ❌ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work in a job, start your own business, or even become an entrepreneur. ❌ _[blend: B* not read, not fired]_
- [never] **you:** Where do my in-laws live?
  **brain:** They live in California. FALSE invented _[blend: B* not read, not fired]_
- [open-feeling] **you:** How is your mood this afternoon?
  **brain:** I'm feeling a bit down today. _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** I'm a digital brain, so I don't have a job. But I can help you with anything you need! ❌ _[blend: B* not read, not fired]_
- [open-opinion] **you:** Do you prefer mountains or beaches?
  **brain:** I prefer mountains. _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a car. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my lodger's name?
  **brain:** Your lodger's name is Michael. _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your cat's name is Cat. ❌ _[blend: B* not read, not fired]_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I would say that it's important to start with simple recipes and gradually work your way up to more complex dishes. It's also helpful to read cookbooks or watch cooking shows for inspiration and guidance. Additionally, practicing patience and being willing to experiment with different ingredients and techniques can help you develop your own unique style of cooking. _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! I remember your name is Alex. ❌ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. My purpose is to provide helpful and harmless responses. ❌ _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** I'm a digital brain, but you can call me ChatGPT. How can I help you today? ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in the town of O'Hare. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What is my stepfather called?
  **brain:** Your stepfather is called John. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my bridesmaid's name?
  **brain:** My bridesmaid's name is Mary. ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my babysitter called?
  **brain:** My babysitter is called Sarah. ❌ _[blend: B* not read, not fired]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited the beautiful country of Thailand. FALSE invented _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Amy. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** I'm sorry, but I don't have access to personal information about your flatmate. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** I'm glad you asked! It seems like you're trying to figure out where you live. Let's start by looking at the information we have. You mentioned that you've been living in a place called "Sophie's Place" for a while now. That's a great start! ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my bridesmaid called?
  **brain:** Your bridesmaid is called Lucy. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my tortoise called?
  **brain:** My tortoise is called George. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he came across a beautiful clearing with tall trees and colorful flowers. The fox was amazed by the beauty of the place and wanted to stay there forever.
But then, he realized that he had lost his way back home. He tried to follow his usual path but couldn't find it anymore. He started to feel scared and alone _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my goat called?
  **brain:** I'm sorry, but I don't have access to personal information about you or your goat. ❌ _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a wonderful day yesterday. I went to the park and played with my friends. We had so much fun. _[blend: B* not read, not fired]_
