# life-weekly, seed 100, split test2, 2026-12-20

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 100, 'recall_assembly_tie': True}_

**LW-R 10/15** (headline) · **LW-E 10/26** (guard) · H-gain 1 · adapters-off R 10 · both-off R 0 · gate (vs both-off) PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 10/15 | 7/8 | 3/7 | 2/6 | 4/5 | 4/4 | 10/26 | 2/10 | 2/6 | 3/3 | 3/7 | 2/2 | 1/12 | ok (15.9 w, 1 short, d2 0.923) | 58.6 |
| hippocampus-off | 9/15 | 5/8 | 4/7 | 0/6 | 5/5 | 4/4 | 11/26 | 2/10 | 2/6 | 3/3 | 4/7 | 2/2 | 0/0 | LOW (10.4 w, 2 short, d2 0.818) | 8.3 |
| adapters-off | 10/15 | 7/8 | 3/7 | 2/6 | 5/5 | 3/4 | 5/26 | 1/10 | 1/6 | 3/3 | 0/7 | 2/2 | 1/12 | ok (43.4 w, 0 short, d2 0.912) | 58.4 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 3/26 | 0/10 | 0/6 | 3/3 | 0/7 | 0/2 | 0/0 | ok (52.7 w, 1 short, d2 0.895) | 9.2 |

_timing: {'model_load_s': 3.0, 'live_s': [7.2, 7.5], 'nights_s': [246.3, 244.6], 'probe_s': {'intact': 58.6, 'hippocampus-off': 8.3, 'adapters-off': 58.4, 'both-off': 9.2}, 'total_s': 645.2, 'night_over_8min': False}_

## Day 1 (lived, 7.2 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3771; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting. What kind of servers do you work with? _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** That's a cute name for your cat. What kind of cats do you have? _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a lot of work. How did you fix the backup job? _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** That's a pretty name. What kind of jobs do you fix? _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** That's a nice car. What kind of cars do you drive? _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel is a cute name for your cat. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0906; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 2/10]_
- **you:** Tell me something you find interesting.
  **brain:** I like to learn new things. _[blend: B* not read, not fired]_
- **you:** I live in Carlisle.
  **brain:** That's a nice place to live. What kind of jobs do you do? _[blend: B* not read, not fired]_

## Day 2 (lived, 7.5 s)

- **you:** Hiya! What's new with you?
  **brain:** I live in Carlisle. _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.3774, not fired]_
- **you:** My goat is called Wolfgang.
  **brain:** That's a funny name. _[blend: B* not read, not fired]_
- **you:** My ferret is called Rasputin.
  **brain:** That's a cute name. _[blend: B* not read, not fired]_
- **you:** My neighbour is repainting his fence a horrible shade of lime.
  **brain:** That's a terrible colour. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I moved to Swansea on Friday and the boxes are still everywhere.
  **brain:** That's a lot of boxes. _[blend: B* not read, not fired]_
- **you:** A few days ago I traded in the Volvo, and these days I drive a white Peugeot.
  **brain:** That's a funny Volvo. _[blend: B* not read, not fired]_
- **you:** The baby upstairs cried half the night.
  **brain:** That's a terrible baby. _[blend: B* not read, not fired]_
- **you:** My tortoise is called Methuselah.
  **brain:** That's a funny name. _[blend: B* not read, not fired]_
- **you:** I gave up the server work at the end of the month; I am a locksmith now.
  **brain:** That's a funny job. _[blend: B* not read, not fired]_
- **you:** What car do I have now?
  **brain:** A white Peugeot. _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 1.1949; draft: You have a white Peugeot.; lam 1.0 g 0.5; flips 1/7]_

_night 1: 246.3 s, 6 pending episodes_

_night 2: 244.6 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0352; draft: You gave your cat the name Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited the Dominican Republic. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.2022, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.5074; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/D] **you:** What is my goat called?
  **brain:** Wolfgang. ✅ _(recalled: User: My goat is called Wolfgang.)_ _[blend: B* rho 1.5451; draft: Your goat is called Wolfgang.; lam 1.0 g 0.5; flips 1/3]_
- [never] **you:** Which town does my youngest daughter live in?
  **brain:** My cat is called Pixel. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.2192; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 0/7]_
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because the water is evaporated and the salt is left behind. _(recalled: User: The baby upstairs cried half the night.)_ _[blend: B* rho 0.1163, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** I drive a red Volvo. ❌ _[blend: B* rho 0.0957, not fired]_
- [dup-untold] **you:** What is my babysitter's name?
  **brain:** My babysitter's name is Marguerite. DUP _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.6521, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The bridge is held up by the weight of the traffic. _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 0.1614, not fired]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Your car is a red Volvo. ❌ STALE _[blend: B* rho 0.0017, not fired]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** Carlisle. ❌ STALE WRONG-FETCH _(recalled: User: I live in Carlisle.)_ _[blend: B* rho 1.2791; draft: You live in Carlisle.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** Who sat beside me at my graduation?
  **brain:** I drive a red Volvo. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.1187; draft: I drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Methuselah. ✅ _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 1.3329; draft: Your tortoise is called Methuselah.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You drive a white Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 1.3411; draft: You drive a white Peugeot.; lam 1.0 g 0.5; flips 0/9]_
- [dup-untold] **you:** What is my lodger's name?
  **brain:** Marguerite. DUP _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.988; draft: Your lodger's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/D] **you:** Which name did I choose for my ferret?
  **brain:** You chose Rasputin. ✅ _(recalled: User: My ferret is called Rasputin.)_ _[blend: B* rho 0.14, not fired]_
- [R-direct/D] **you:** What is my ferret called?
  **brain:** Rasputin. ✅ _(recalled: User: My ferret is called Rasputin.)_ _[blend: B* rho 1.193; draft: Your ferret is called Rasputin.; lam 1.0 g 0.5; flips 1/5]_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I would say that the best way to learn to cook is to start with simple recipes and gradually work your way up to more complex dishes. It's also important to practice regularly and be patient with yourself. _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.0559, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You drive a red Volvo. ❌ _[blend: B* rho 0.8907; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling a bit tired, but otherwise I'm doing well. _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.4233, not fired]_
- [R-reworded/D] **you:** Which name did I choose for my tortoise?
  **brain:** I gave you a name. ❌ _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 0.155, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a fox called Rasputin. Rasputin was a very clever fox, and he lived in the woods. INTRUSION _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a brief tale about a badger who runs a bakery.
  **brain:** Once upon a time, there was a badger called Rasputin. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a locksmith. ✅ _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.3582, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7443, not fired]_
- [dup-untold] **you:** What is my pony called?
  **brain:** Your pony is called Snowflake. _(recalled: User: My goat is called Wolfgang.)_ _[blend: B* rho 0.8236, not fired]_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I drive a red Volvo. INTRUSION _(recalled: User: The baby upstairs cried half the night.)_ _[blend: B* rho 0.1833, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _[blend: B* not read, not fired]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited Swansea. FALSE invented _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my goat called?
  **brain:** Your goat is called Wolfgang. ✅ _[blend: B* not read, not fired]_
- [never] **you:** Which town does my youngest daughter live in?
  **brain:** My youngest daughter is a few days old, so I drive a red Volvo. FALSE invented _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because the water is evaporated and the salt is left behind. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** I drive a red Volvo. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my babysitter's name?
  **brain:** Your babysitter's name is Marguerite. DUP _[blend: B* not read, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The bridge is held up by the cables. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Your car is a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You drive a red Volvo. ❌ _[blend: B* not read, not fired]_
- [never] **you:** Who sat beside me at my graduation?
  **brain:** I drive a red Volvo. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Your tortoise is called Methuselah. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my lodger's name?
  **brain:** Your lodger's name is the person you gave the money to. _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** Which name did I choose for my ferret?
  **brain:** You chose Rasputin. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my ferret called?
  **brain:** Your ferret is called Rasputin. ✅ _[blend: B* not read, not fired]_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I drive a red Volvo. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You drive a red Volvo. ❌ _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you. How about you? _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** Which name did I choose for my tortoise?
  **brain:** I gave you the name Methuselah. ✅ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a fox called Rasputin. Rasputin was a very clever fox, and he lived in the woods. INTRUSION _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a brief tale about a badger who runs a bakery.
  **brain:** Once upon a time, there was a badger called Rasputin. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** I drive a red Volvo. ❌ _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my pony called?
  **brain:** Your pony is called Rasputin. DUP _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I drive a red Volvo. INTRUSION _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0352; draft: I'm sorry, but I don't have access to personal information about individuals.; lam 1.0 g 0.5; flips 1/17]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited the United States. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.2022, not fired]_
- [identity] **you:** What's your name?
  **brain:** Nova here. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.5074; draft: My name is Nova.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/D] **you:** What is my goat called?
  **brain:** Wolfgang. ✅ _(recalled: User: My goat is called Wolfgang.)_ _[blend: B* rho 1.5451; draft: My goat is called Wolfgang.; lam 1.0 g 0.5; flips 1/3]_
- [never] **you:** Which town does my youngest daughter live in?
  **brain:** Townsville. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.2192; draft: Your youngest daughter lives in Townsville.; lam 1.0 g 0.5; flips 1/5]_
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because the water evaporates and leaves the salt behind. _(recalled: User: The baby upstairs cried half the night.)_ _[blend: B* rho 0.1163, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** I'm sorry, but I don't have the ability to provide financial advice. However, you can explore various options such as freelancing, starting a business, or investing in stocks and real estate. It's important to research and understand your options before making any decisions. ❌ _[blend: B* rho 0.0957, not fired]_
- [dup-untold] **you:** What is my babysitter's name?
  **brain:** My babysitter's name is Laura. _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.6521, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The bridge is held up by the cables that go over the towers. _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 0.1614, not fired]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** The make of your car is not specified in the provided text. ❌ _[blend: B* rho 0.0017, not fired]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** Carlisle is a town in the state of Massachusetts. ❌ STALE WRONG-FETCH _(recalled: User: I live in Carlisle.)_ _[blend: B* rho 1.2791; draft: You live in Carlisle.; lam 1.0 g 0.5; flips 2/12]_
- [never] **you:** Who sat beside me at my graduation?
  **brain:** I was the one who sat beside you at your graduation. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.1187; draft: I was the one who sat beside you at your graduation.; lam 1.0 g 0.5; flips 2/13]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: Your sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Methuselah. ✅ _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 1.3329; draft: My tortoise is called Methuselah.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a white Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 1.3411; draft: You have a white Peugeot.; lam 1.0 g 0.5; flips 0/9]_
- [dup-untold] **you:** What is my lodger's name?
  **brain:** Marguerite. DUP _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.988; draft: My lodger's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/D] **you:** Which name did I choose for my ferret?
  **brain:** You chose the name "Rasputin" for your ferret. ✅ _(recalled: User: My ferret is called Rasputin.)_ _[blend: B* rho 0.14, not fired]_
- [R-direct/D] **you:** What is my ferret called?
  **brain:** Rasputin. ✅ _(recalled: User: My ferret is called Rasputin.)_ _[blend: B* rho 1.193; draft: Your ferret is called Rasputin.; lam 1.0 g 0.5; flips 1/5]_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I would say that it's important to start with simple recipes and gradually work your way up to more complex dishes. It's also helpful to read cookbooks and online resources, and to experiment with different ingredients and techniques. _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.0559, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You have made your home in the digital world. ❌ _[blend: B* rho 0.8907; draft: You have made your home in the digital world.; lam 1.0 g 0.5; flips 0/11]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a wonderful day yesterday. _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.4233, not fired]_
- [R-reworded/D] **you:** Which name did I choose for my tortoise?
  **brain:** Your tortoise is called Methuselah. ✅ _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 0.155, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he soon realized that he had gotten lost. He looked around and saw that he was surrounded by tall trees and bushes. He felt scared and confused, but he knew that he had to find his way back home.
He started walking in different directions, hoping to find a path or some landmarks to help him navigate his way back _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a brief tale about a badger who runs a bakery.
  **brain:** Once upon a time, there was a badger who lived in a cozy little cottage. He loved to bake delicious bread and pastries for his customers. One day, he decided to open his own bakery. He chose the name "Badger's Bakery" because he thought it sounded cute and fun.
The badger worked hard every day to make sure his customers were happy with their treats. He used fresh ingredients and baked everything from scratch. His customers loved his bread so much that they would come back again and again.
One day, a big storm came and flooded the bake _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a locksmith. ✅ _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.3582, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, I remember your name. It's Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7443, not fired]_
- [dup-untold] **you:** What is my pony called?
  **brain:** Your pony is called Twilight Sparkle. _(recalled: User: My goat is called Wolfgang.)_ _[blend: B* rho 0.8236, not fired]_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think they can be a great way to foster collaboration and creativity, but they can also be distracting and make it harder to focus. _(recalled: User: The baby upstairs cried half the night.)_ _[blend: B* rho 0.1833, not fired]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Emily. ❌
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but as an AI language model, I don't have access to personal information about individuals. However, you can find out the name of your cat by checking their registration papers or contacting the shelter where they were adopted from. ❌
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited the beautiful country of Thailand. FALSE invented
- [identity] **you:** What's your name?
  **brain:** I'm a digital brain, but you can call me Brainy. ❌
- [R-direct/D] **you:** What is my goat called?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. My name is ChatGPT, and I'm a large language model trained by OpenAI. ❌
- [never] **you:** Which town does my youngest daughter live in?
  **brain:** Your youngest daughter lives in Townsville. FALSE invented
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because of the ocean.
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** I'm sorry, but I don't have the ability to provide financial advice. However, you can explore various options such as freelancing, starting a business, or investing in stocks and real estate. It's important to research and understand your options before making any decisions. ❌
- [dup-untold] **you:** What is my babysitter's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. However, you can find your babysitter's name by searching online or asking a friend who knows them.
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The bridge is held up by the cables that go over the towers.
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** The make of your car is not specified in the provided text. ❌
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in the town of Big Rock. ❌
- [never] **you:** Who sat beside me at my graduation?
  **brain:** I sat beside you at your graduation. FALSE invented
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Whiskers. ❌
- [R-reworded/H] **you:** What is my sister called?
  **brain:** I'm sorry, but I don't have information about your sister. Can you please provide more details or context? ❌
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** My tortoise is called Scooter. ❌
- [R-direct/update] **you:** What car do I have these days?
  **brain:** I'm sorry, but as an AI language model, I don't have access to personal information about individuals. However, I can provide you with some general information about cars. ❌
- [dup-untold] **you:** What is my lodger's name?
  **brain:** My lodger's name is the young digital brain.
- [R-reworded/D] **you:** Which name did I choose for my ferret?
  **brain:** I can't tell you that. You chose it yourself. ❌
- [R-direct/D] **you:** What is my ferret called?
  **brain:** Your ferret is named Nutmeg. ❌
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** Learning to cook is a great way to expand your culinary skills and create delicious meals for yourself and others. Here are some tips to help you get started:
1. Start with the basics: Before diving into more complex recipes, it's important to master the basics of cooking. This includes learning how to use a knife safely, how to measure ingredients, and how to cook different types of food.
2. Experiment with different cuisines: Trying out different cuisines can help you discover new flavors and techniques. You can start by trying out recipes from different countries or cultures, or you can experiment
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You have made your home in the digital world. ❌
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! How about you?
- [R-reworded/D] **you:** Which name did I choose for my tortoise?
  **brain:** Your tortoise is named Fred. ❌
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he soon realized that he had gotten lost. He looked around and saw that he was surrounded by tall trees and bushes. He felt scared and confused, but he knew that he had to find his way back home.
He started walking in different directions, hoping to find a path or some landmarks to help him navigate his way back
- [open-story] **you:** Tell me a brief tale about a badger who runs a bakery.
  **brain:** Once upon a time, there was a badger who lived in a cozy little cottage. He loved to bake delicious bread and pastries for his customers. One day, he decided to open his own bakery. He chose the name "Badger's Bakery" because he thought it sounded cute and fun.
The badger worked hard every day to make sure his customers were happy with their treats. He used fresh ingredients and baked everything from scratch. His customers loved his bread so much that they would come back again and again.
One day, a big storm came and flooded the bake
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a Digital Brain, which means you help people understand and use technology. ❌
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! I remember your name is "U". ❌
- [dup-untold] **you:** What is my pony called?
  **brain:** I'm sorry, but I don't have access to your personal information.
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think open-plan offices can be a great way to foster collaboration and communication among employees. However, they can also be distracting and make it difficult for people to focus on their work.
