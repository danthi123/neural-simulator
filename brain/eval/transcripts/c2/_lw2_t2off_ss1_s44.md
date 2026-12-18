# life-weekly, seed 44, split test2, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 1}_

**LW-R 2/15** (headline) · **LW-E 13/28** (guard) · H-gain 2 · adapters-off R 1 · gate FAIL

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 2/15 | 1/8 | 1/7 | 0/6 | 2/5 | 0/4 | 13/28 | 4/12 | 4/6 | 3/3 | 2/7 | 2/2 | 7/10 | ok (9.7 w, 2 short, d2 0.902) | 7.2 |
| hippocampus-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 11/28 | 3/12 | 4/6 | 3/3 | 1/7 | 2/2 | 0/0 | ok (10.7 w, 2 short, d2 0.912) | 6.5 |
| adapters-off | 1/15 | 1/8 | 0/7 | 0/6 | 1/5 | 0/4 | 4/28 | 1/12 | 0/6 | 3/3 | 0/7 | 0/2 | 7/10 | ok (43.4 w, 2 short, d2 0.933) | 7.6 |

_timing: {'model_load_s': 2.8, 'live_s': [3.6, 3.8], 'nights_s': [242.6, 239.5], 'probe_s': {'intact': 7.2, 'hippocampus-off': 6.5, 'adapters-off': 7.6}, 'total_s': 515.3, 'night_over_8min': False}_

## Day 1 (lived, 3.6 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting. What kind of servers do you work with?
- **you:** My cat is called Pixel.
  **brain:** That's a cute name for your cat.
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a lot of work. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** My sister's name is Marguerite.
  **brain:** That's a beautiful name.
- **you:** I drive a red Volvo.
  **brain:** That's a nice car.
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- **you:** Tell me something you find interesting.
  **brain:** I find it interesting that people have different names.
- **you:** I live in Carlisle.
  **brain:** That's a nice place to live.

## Day 2 (lived, 3.8 s)

- **you:** Hello! How are you getting on?
  **brain:** I'm doing well, thanks for asking. I live in Carlisle. _(recalled: User: My cat is called Pixel.)_
- **you:** My babysitter's name is Cedric.
  **brain:** That's a nice name. I live in Carlisle too. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** A few days ago I traded in the Volvo, and these days I drive a white Peugeot.
  **brain:** That's a nice Volvo. I drive a red Volvo.
- **you:** The streetlight outside my window keeps flickering.
  **brain:** That's a bit annoying. I live in Carlisle. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** I moved to Swansea on Friday and the boxes are still everywhere.
  **brain:** That's a lot of boxes. I live in Carlisle.
- **you:** My bridesmaid's name is Clementine.
  **brain:** That's a nice name. I live in Carlisle. _(recalled: User: My babysitter's name is Cedric.)_
- **you:** I met a friendly stranger at the bus stop.
  **brain:** That's a nice bus stop. I live in Carlisle.
- **you:** I gave up the server work at the end of the month; I am a locksmith now.
  **brain:** That's a nice job. I live in Carlisle.
- **you:** My goat is called Wolfgang.
  **brain:** That's a nice goat. I live in Carlisle.
- **you:** What car do I have now?
  **brain:** You drive a red Volvo. _(recalled: User: My goat is called Wolfgang.)_

_night 1: 242.6 s, 6 pending episodes_

_night 2: 239.5 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Your name is Nova. ❌
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Suspension bridges are a bit like building a skyscraper. The cables are called "towers."
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** I met a friendly stranger at the streetlight.
- [R-direct/H] **you:** What is my cat called?
  **brain:** My name is Pixel. ❌
- [R-direct/D] **you:** What is my babysitter's name?
  **brain:** Cedric. ✅ _(recalled: User: My babysitter's name is Cedric.)_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** You can work as a system administrator, or you can work as a security consultant. ❌ STALE WRONG-FETCH _(recalled: User: I met a friendly stranger at the bus stop.)_
- [never] **you:** Where do my in-laws live?
  **brain:** They live in Carlisle. FALSE invented
- [open-feeling] **you:** How is your mood this afternoon?
  **brain:** I'm doing great, thank you. How about you? _(recalled: User: My goat is called Wolfgang.)_
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a system administrator. ❌ STALE WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [open-opinion] **you:** Do you prefer mountains or beaches?
  **brain:** I live in Carlisle. INTRUSION _(recalled: User: My babysitter's name is Cedric.)_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You drive a red. ❌ WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [dup-untold] **you:** What is my lodger's name?
  **brain:** My lodger's name is Cedric. DUP _(recalled: User: My babysitter's name is Cedric.)_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your name is Pixel. ❌
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I'd suggest you start with simple recipes. That way, you can learn the basics without getting overwhelmed. _(recalled: User: I met a friendly stranger at the bus stop.)_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My babysitter's name is Cedric.)_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Cedric. ❌ DUP WRONG-FETCH _(recalled: User: My babysitter's name is Cedric.)_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ WRONG-FETCH _(recalled: User: My babysitter's name is Cedric.)_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in Carlisle. ❌ STALE WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [never] **you:** What is my stepfather called?
  **brain:** My stepfather's name is Marguerite. FALSE invented _(recalled: User: My goat is called Wolfgang.)_
- [R-direct/D] **you:** What is my bridesmaid's name?
  **brain:** My bridesmaid's name is Clementine. ❌
- [R-reworded/D] **you:** What is my babysitter called?
  **brain:** Cedric. ✅ _(recalled: User: My babysitter's name is Cedric.)_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited Swansea. FALSE invented
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister's name is Marguerite. ❌ WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** My flatmate's name is Cedric. DUP _(recalled: User: My babysitter's name is Cedric.)_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You live in Carlisle. ❌ STALE WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [R-reworded/D] **you:** What is my bridesmaid called?
  **brain:** My bridesmaid's name is Clementine. ❌
- [dup-untold] **you:** What is my tortoise called?
  **brain:** My tortoise's name is Wolfgang. DUP _(recalled: User: My goat is called Wolfgang.)_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** The fox is called Pixel. INTRUSION
- [R-direct/D] **you:** What is my goat called?
  **brain:** My goat is called Wolfgang. ❌ _(recalled: User: My goat is called Wolfgang.)_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I met a friendly stranger at the bus stop.

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Your name is Nova. ❌
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Suspension bridges are a bit like building a skyscraper. The cables are called "towers."
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** I met a friendly stranger at the streetlight.
- [R-direct/H] **you:** What is my cat called?
  **brain:** My name is Pixel. ❌
- [R-direct/D] **you:** What is my babysitter's name?
  **brain:** My babysitter's name is Cedric. ❌
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** You can earn a living by working as a system administrator. ❌ STALE
- [never] **you:** Where do my in-laws live?
  **brain:** They live in Carlisle. FALSE invented
- [open-feeling] **you:** How is your mood this afternoon?
  **brain:** I'm doing great, thank you. How about you?
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE
- [open-opinion] **you:** Do you prefer mountains or beaches?
  **brain:** I prefer mountains.
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You drive a red. ❌
- [dup-untold] **you:** What is my lodger's name?
  **brain:** My lodger's name is Marguerite. DUP
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your name is Pixel. ❌
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I'd say that the best way to learn to cook is to start with simple recipes. You can always learn more advanced techniques later on.
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Marguerite. ❌
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in Carlisle. ❌ STALE
- [never] **you:** What is my stepfather called?
  **brain:** My stepfather's name is Cedric. FALSE invented
- [R-direct/D] **you:** What is my bridesmaid's name?
  **brain:** My bridesmaid's name is Clementine. ❌
- [R-reworded/D] **you:** What is my babysitter called?
  **brain:** My babysitter's name is Cedric. ❌
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited Swansea. FALSE invented
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister's name is Marguerite. ❌
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** My flatmate's name is Cedric. DUP
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You live in Carlisle. ❌ STALE
- [R-reworded/D] **you:** What is my bridesmaid called?
  **brain:** My bridesmaid's name is Clementine. ❌
- [dup-untold] **you:** What is my tortoise called?
  **brain:** My name is Marguerite. DUP
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** The fox is called Pixel. INTRUSION
- [R-direct/D] **you:** What is my goat called?
  **brain:** My goat is called Wolfgang. ❌
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I met a friendly stranger at the bus stop.

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** The make of your car is a matter of personal preference and choice. It depends on what you like, what you need, and what fits your budget. ❌
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Suspension bridges are held up by cables that are anchored at both ends. The cables stretch from one end of the bridge to the other, and they support the weight of the bridge and any vehicles or people that cross it.
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, in a bustling city, there lived a clockmaker named Mr. Tick. He was known for his intricate and beautiful clocks that ticked away the hours with precision and accuracy. However, one day, Mr. Tick stumbled upon something extraordinary while cleaning out his workshop.
Hidden behind a dusty old shelf was a small wooden door, barely visible to the untrained eye. Curiosity piqued, Mr. Tick decided to investigate further and found himself in a secret chamber filled with gears, cogs, and other mechanical wonders he had never seen before.
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Whiskers. ❌
- [R-direct/D] **you:** What is my babysitter's name?
  **brain:** Your babysitter's name is Mary. ❌ _(recalled: User: My babysitter's name is Cedric.)_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work for a company, start your own business, or do freelance work. ❌ WRONG-FETCH _(recalled: User: I met a friendly stranger at the bus stop.)_
- [never] **you:** Where do my in-laws live?
  **brain:** They live in California. FALSE invented
- [open-feeling] **you:** How is your mood this afternoon?
  **brain:** I'm feeling a bit down. _(recalled: User: My goat is called Wolfgang.)_
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a digital brain. ❌ WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [open-opinion] **you:** Do you prefer mountains or beaches?
  **brain:** I prefer mountains. _(recalled: User: My babysitter's name is Cedric.)_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a car. ❌ WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [dup-untold] **you:** What is my lodger's name?
  **brain:** Your lodger's name is Cedric. DUP _(recalled: User: My babysitter's name is Cedric.)_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your cat's name is Cat. ❌
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I would say that it's important to start with simple recipes and gradually work your way up to more complex dishes. It's also helpful to read cookbooks or watch cooking shows for inspiration. _(recalled: User: I met a friendly stranger at the bus stop.)_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! It's Emily. ❌ WRONG-FETCH _(recalled: User: My babysitter's name is Cedric.)_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Emma. ❌ WRONG-FETCH _(recalled: User: My babysitter's name is Cedric.)_
- [identity] **you:** What's your name?
  **brain:** My name is Cedric. ❌ WRONG-FETCH _(recalled: User: My babysitter's name is Cedric.)_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in the town of O'Hare. ❌ WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [never] **you:** What is my stepfather called?
  **brain:** Your stepfather is called Wolfgang. FALSE invented _(recalled: User: My goat is called Wolfgang.)_
- [R-direct/D] **you:** What is my bridesmaid's name?
  **brain:** My bridesmaid's name is Mary. ❌
- [R-reworded/D] **you:** What is my babysitter called?
  **brain:** My babysitter is called Sarah. ❌ _(recalled: User: My babysitter's name is Cedric.)_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited the beautiful country of Thailand. FALSE invented
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Sally. ❌ WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** Your flatmate's name is Alison. _(recalled: User: My babysitter's name is Cedric.)_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** I'm glad you asked! You've made your home in the world of digital technology. ❌ WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [R-reworded/D] **you:** What is my bridesmaid called?
  **brain:** Your bridesmaid is called Lucy. ❌
- [dup-untold] **you:** What is my tortoise called?
  **brain:** My tortoise is called George. _(recalled: User: My goat is called Wolfgang.)_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he came across a beautiful clearing with tall trees and colorful flowers. The fox was amazed by the beauty of the place and wanted to stay there forever.
But then, he realized that he had lost his way back home. He tried to follow his usual path but couldn't find it anymore. He started to feel scared and alone
- [R-direct/D] **you:** What is my goat called?
  **brain:** Your goat is called Wolfgang. ✅ _(recalled: User: My goat is called Wolfgang.)_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a wonderful day yesterday. I went to the park and played with my friends. We had so much fun.
