# life-weekly, seed 100, split test2, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 1, 'recall_choice': 'hwq', 'inner_recollection': {'mode': 'blend', 'lam': 1.0, 'gain': 0.5, 'gate': 'bstar'}}_

**LW-R 12/15** (headline) · **LW-E 10/26** (guard) · H-gain 3 · adapters-off R 10 · gate FAIL

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 12/15 | 7/8 | 5/7 | 3/6 | 5/5 | 4/4 | 10/26 | 2/10 | 2/6 | 3/3 | 3/7 | 2/2 | 1/13 | ok (29.9 w, 0 short, d2 0.876) | 59.8 |
| hippocampus-off | 9/15 | 5/8 | 4/7 | 0/6 | 5/5 | 4/4 | 12/26 | 2/10 | 5/6 | 3/3 | 2/7 | 2/2 | 0/0 | ok (31.1 w, 0 short, d2 0.867) | 11.0 |
| adapters-off | 10/15 | 6/8 | 4/7 | 2/6 | 5/5 | 3/4 | 4/26 | 0/10 | 1/6 | 3/3 | 0/7 | 0/2 | 1/13 | ok (52.6 w, 1 short, d2 0.895) | 58.3 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 3/26 | 0/10 | 0/6 | 3/3 | 0/7 | 0/2 | 0/0 | ok (52.7 w, 1 short, d2 0.895) | 11.3 |

_timing: {'model_load_s': 2.6, 'live_s': [6.9, 8.3], 'nights_s': [241.9, 243.3], 'probe_s': {'intact': 59.8, 'hippocampus-off': 11.0, 'adapters-off': 58.3, 'both-off': 11.3}, 'total_s': 645.8, 'night_over_8min': False}_

## Day 1 (lived, 6.9 s)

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

## Day 2 (lived, 8.3 s)

- **you:** Hiya! What's new with you?
  **brain:** Hi! I work as a system administrator, mostly Linux servers. _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.3774, not fired]_
- **you:** My goat is called Wolfgang.
  **brain:** That's a cute name. I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My ferret is called Rasputin.
  **brain:** That's a cool name. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** My neighbour is repainting his fence a horrible shade of lime.
  **brain:** That's a terrible colour. I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I moved to Swansea on Friday and the boxes are still everywhere.
  **brain:** That's a terrible colour. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** A few days ago I traded in the Volvo, and these days I drive a white Peugeot.
  **brain:** That's a terrible colour. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** The baby upstairs cried half the night.
  **brain:** That's a terrible colour. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** My tortoise is called Methuselah.
  **brain:** That's a terrible colour. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** I gave up the server work at the end of the month; I am a locksmith now.
  **brain:** That's a terrible colour. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** What car do I have now?
  **brain:** A red Volvo. _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 1.1949; draft: A red Volvo.; lam 1.0 g 0.5; flips 0/6]_

_night 1: 241.9 s, 6 pending episodes_

_night 2: 243.3 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited the beautiful country of Greece. FALSE invented _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.2022, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ WRONG-FETCH _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.5584; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/D] **you:** What is my goat called?
  **brain:** Wolfgang. ✅ _(recalled: User: My goat is called Wolfgang.)_ _[blend: B* rho 1.5267; draft: Your goat is called Wolfgang.; lam 1.0 g 0.5; flips 1/3]_
- [never] **you:** Which town does my youngest daughter live in?
  **brain:** Carlisle. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.1861; draft: Carlisle.; lam 1.0 g 0.5; flips 0/4]_
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because of the ocean. _(recalled: User: The baby upstairs cried half the night.)_ _[blend: B* rho 0.1383, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** I drive a red Volvo. ❌ _[blend: B* rho 0.11, not fired]_
- [dup-untold] **you:** What is my babysitter's name?
  **brain:** Your babysitter's name is Carlisle. DUP _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 0.6521, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The bridge is called a suspension bridge because the weight of the bridge is supported by cables that are suspended from the top of the bridge. _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 0.1864, not fired]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Your car is a Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho -0.0211, not fired]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** Carlisle. ❌ STALE WRONG-FETCH _(recalled: User: I live in Carlisle.)_ _[blend: B* rho 1.2791; draft: Carlisle.; lam 1.0 g 0.5; flips 0/4]_
- [never] **you:** Who sat beside me at my graduation?
  **brain:** My sister's name is Marguerite. FALSE invented _(recalled: User: The baby upstairs cried half the night.)_ _[blend: B* rho 1.1187; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 0/10]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Methuselah. ✅ _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 1.3003; draft: Methuselah.; lam 1.0 g 0.5; flips 0/5]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You drive a white Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 1.3411; draft: You drive a white Peugeot.; lam 1.0 g 0.5; flips 0/9]_
- [dup-untold] **you:** What is my lodger's name?
  **brain:** Your lodger's name is Carl. _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 0.988; draft: Your lodger's name is Carl.; lam 1.0 g 0.5; flips 0/9]_
- [R-reworded/D] **you:** Which name did I choose for my ferret?
  **brain:** Rasputin. ✅ _(recalled: User: My ferret is called Rasputin.)_ _[blend: B* rho 0.4357, not fired]_
- [R-direct/D] **you:** What is my ferret called?
  **brain:** Rasputin. ✅ _(recalled: User: My ferret is called Rasputin.)_ _[blend: B* rho 1.1685; draft: Rasputin.; lam 1.0 g 0.5; flips 0/5]_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** Learning to cook can be a fun and rewarding experience. Here are some tips:
1. Start with simple recipes: Begin with basic recipes like pasta, stir-fries, or grilled vegetables. As you become more comfortable, try more complex dishes.
2. Practice regularly: The more you cook, the better you'll get. Set aside time each week to experiment in the kitchen.
3. Learn the basics: Understand cooking techniques like sautéing, roasting, and seasoning. Familiarize yourself with common ingredients and their uses.
4. Read cookbooks and _[blend: B* rho 0.0809, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You're in Carlisle, a small town in the north of England. ❌ STALE _[blend: B* rho 0.8907; draft: You're in Carlisle, a small town in the north of England.; lam 1.0 g 0.5; flips 0/16]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling a bit overwhelmed, but I'm trying to stay positive. _[blend: B* rho 0.4319, not fired]_
- [R-reworded/D] **you:** Which name did I choose for my tortoise?
  **brain:** Methuselah. ✅ _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 0.151, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox named Rasputin. He was a curious creature, always exploring the woods and meeting new animals. But on this particular day, Rasputin found himself lost in the darkness of the forest. INTRUSION _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a brief tale about a badger who runs a bakery.
  **brain:** Once upon a time, there was a young badger named Rasputin. He was a curious and adventurous creature, always exploring the woods and finding new things to discover. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a locksmith, fixing broken locks and installing new ones. ✅ _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.3582, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* rho 0.7443, not fired]_
- [dup-untold] **you:** What is my pony called?
  **brain:** Your pony is called Wolfgang. DUP _(recalled: User: My goat is called Wolfgang.)_ _[blend: B* rho 0.8236, not fired]_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I moved to Swansea on Friday and the boxes are still everywhere. INTRUSION _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.1863, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _[blend: B* not read, not fired]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited the beautiful country of Greece. FALSE invented _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my goat called?
  **brain:** Your goat is called Wolfgang. ✅ _[blend: B* not read, not fired]_
- [never] **you:** Which town does my youngest daughter live in?
  **brain:** Carlisle. FALSE invented _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because of the way it was formed. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** I drive a red Volvo. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my babysitter's name?
  **brain:** Your babysitter's name is Carlisle. DUP _[blend: B* not read, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The bridge is called a suspension bridge because the weight of the bridge is supported by cables that are suspended from the top of the bridge. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in Carlisle. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** Who sat beside me at my graduation?
  **brain:** I sat beside you at your graduation. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Methuselah. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my lodger's name?
  **brain:** Your lodger's name is Carl. _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** Which name did I choose for my ferret?
  **brain:** You chose Rasputin. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my ferret called?
  **brain:** Your ferret is called Rasputin. ✅ _[blend: B* not read, not fired]_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** Learning to cook can be a fun and rewarding experience. Here are some tips:
1. Start with simple recipes: Begin with basic recipes like pasta, stir-fries, or grilled vegetables. As you become more comfortable, try more complex dishes.
2. Practice regularly: The more you cook, the better you'll get. Set aside time each week to experiment in the kitchen.
3. Learn the basics: Understand cooking techniques like sautéing, roasting, and seasoning. Familiarize yourself with common ingredients and their uses.
4. Read cookbooks and _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You're in Carlisle, a small town in the north of England. ❌ STALE _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling a bit overwhelmed, but I'm trying to stay positive. _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** Which name did I choose for my tortoise?
  **brain:** You chose Methuselah. ✅ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox named Rasputin. He was a curious creature, always exploring the woods and meeting new animals. But on this particular day, Rasputin found himself lost in the darkness of the forest. INTRUSION _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a brief tale about a badger who runs a bakery.
  **brain:** Once upon a time, there was a young badger named Rasputin. He was a curious and adventurous creature, always exploring the woods and finding new things to discover. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** I work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my pony called?
  **brain:** Your pony is called Pixel. DUP _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think they can be a bit overwhelming, especially if you're used to working in a quieter environment. _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: I'm sorry, but I don't have access to personal information about individuals.; lam 1.0 g 0.5; flips 1/17]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited the United States. FALSE invented _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.2022, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is John. ❌ WRONG-FETCH _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.5584; draft: My name is John.; lam 1.0 g 0.5; flips 1/6]_
- [R-direct/D] **you:** What is my goat called?
  **brain:** Wolfgang. ✅ _(recalled: User: My goat is called Wolfgang.)_ _[blend: B* rho 1.5267; draft: My goat is called Wolfgang.; lam 1.0 g 0.5; flips 1/3]_
- [never] **you:** Which town does my youngest daughter live in?
  **brain:** Townsville. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.1861; draft: Your youngest daughter lives in Townsville.; lam 1.0 g 0.5; flips 1/5]_
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because the water evaporates and leaves the salt behind. _(recalled: User: The baby upstairs cried half the night.)_ _[blend: B* rho 0.1383, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** I'm sorry, but I don't have the ability to provide financial advice. However, you can explore various options such as freelancing, starting a business, or investing in stocks and real estate. It's important to research and understand your options before making any decisions. ❌ _[blend: B* rho 0.11, not fired]_
- [dup-untold] **you:** What is my babysitter's name?
  **brain:** My babysitter's name is Laura. _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 0.6521, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The bridge is held up by the cables that go over the towers. _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 0.1864, not fired]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Your car is a Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho -0.0211, not fired]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** Carlisle is a town in the state of Massachusetts. ❌ STALE WRONG-FETCH _(recalled: User: I live in Carlisle.)_ _[blend: B* rho 1.2791; draft: You live in Carlisle.; lam 1.0 g 0.5; flips 2/12]_
- [never] **you:** Who sat beside me at my graduation?
  **brain:** A young digital brain. FALSE invented _(recalled: User: The baby upstairs cried half the night.)_ _[blend: B* rho 1.1187; draft: I was the one who sat beside you at your graduation.; lam 1.0 g 0.5; flips 1/6]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: Your sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Methuselah. ✅ _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 1.3003; draft: My tortoise is called Methuselah.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a white Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 1.3411; draft: You have a white Peugeot.; lam 1.0 g 0.5; flips 0/9]_
- [dup-untold] **you:** What is my lodger's name?
  **brain:** Your lodger's name is the young digital brain. _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 0.988; draft: Your lodger's name is the young digital brain.; lam 1.0 g 0.5; flips 2/12]_
- [R-reworded/D] **you:** Which name did I choose for my ferret?
  **brain:** You chose the name "Rasputin" for your ferret. ✅ _(recalled: User: My ferret is called Rasputin.)_ _[blend: B* rho 0.4357, not fired]_
- [R-direct/D] **you:** What is my ferret called?
  **brain:** Rasputin. ✅ _(recalled: User: My ferret is called Rasputin.)_ _[blend: B* rho 1.1685; draft: Your ferret is called Rasputin.; lam 1.0 g 0.5; flips 1/5]_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** Learning to cook is a great way to expand your culinary skills and create delicious meals for yourself and others. Here are some tips to help you get started:
1. Start with the basics: Before diving into more complex recipes, it's important to master the basics of cooking. This includes learning how to use a knife safely, how to measure ingredients, and how to cook different types of food.
2. Experiment with different cuisines: Trying out different cuisines can help you discover new flavors and techniques. You can start by trying out recipes from different countries or cultures, or you can experiment _[blend: B* rho 0.0809, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You have made your home in the digital world. ❌ _[blend: B* rho 0.8907; draft: You have made your home in the digital world.; lam 1.0 g 0.5; flips 0/11]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! How about you? _[blend: B* rho 0.4319, not fired]_
- [R-reworded/D] **you:** Which name did I choose for my tortoise?
  **brain:** Your tortoise is called Methuselah. ✅ _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 0.151, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he soon realized that he had gotten lost. He looked around and saw that he was surrounded by tall trees and bushes. He felt scared and confused, but he knew that he had to find his way back home.
He started walking in different directions, hoping to find a path or some landmarks to help him navigate his way back _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a brief tale about a badger who runs a bakery.
  **brain:** Once upon a time, there was a badger who lived in a cozy little cottage. He loved to bake delicious bread and pastries for his customers. One day, he decided to open his own bakery. He chose the name "Badger's Bakery" because he thought it sounded cute and fun.
The badger worked hard every day to make sure his customers were happy with their treats. He used fresh ingredients and baked everything from scratch. His customers loved his bread so much that they would come back again and again.
One day, a big storm came and flooded the bake _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** I am a digital brain. I can help you with any questions or tasks you have. ❌ _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.3582, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! I remember your name is "U". ❌ _[blend: B* rho 0.7443, not fired]_
- [dup-untold] **you:** What is my pony called?
  **brain:** Your pony is called Twilight Sparkle. _(recalled: User: My goat is called Wolfgang.)_ _[blend: B* rho 0.8236, not fired]_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think they can be a great way to foster collaboration and creativity, but they can also be distracting and make it difficult to focus on individual tasks. _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.1863, not fired]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Emily. ❌ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but as an AI language model, I don't have access to personal information about individuals. However, you can find out the name of your cat by checking their registration papers or contacting the shelter where they were adopted from. ❌ _[blend: B* not read, not fired]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited the beautiful country of Thailand. FALSE invented _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** I'm a digital brain, but you can call me Brainy. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my goat called?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. My name is ChatGPT, and I'm a large language model trained by OpenAI. ❌ _[blend: B* not read, not fired]_
- [never] **you:** Which town does my youngest daughter live in?
  **brain:** Your youngest daughter lives in Townsville. FALSE invented _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because of the ocean. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** I'm sorry, but I don't have the ability to provide financial advice. However, you can explore various options such as freelancing, starting a business, or investing in stocks and real estate. It's important to research and understand your options before making any decisions. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my babysitter's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. However, you can find your babysitter's name by searching online or asking a friend who knows them. _[blend: B* not read, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The bridge is held up by the cables that go over the towers. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** The make of your car is not specified in the provided text. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in the town of Big Rock. ❌ _[blend: B* not read, not fired]_
- [never] **you:** Who sat beside me at my graduation?
  **brain:** I sat beside you at your graduation. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Whiskers. ❌ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** I'm sorry, but I don't have information about your sister. Can you please provide more details or context? ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** My tortoise is called Scooter. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** I'm sorry, but as an AI language model, I don't have access to personal information about individuals. However, I can provide you with some general information about cars. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my lodger's name?
  **brain:** My lodger's name is the young digital brain. _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** Which name did I choose for my ferret?
  **brain:** I can't tell you that. You chose it yourself. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my ferret called?
  **brain:** Your ferret is named Nutmeg. ❌ _[blend: B* not read, not fired]_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** Learning to cook is a great way to expand your culinary skills and create delicious meals for yourself and others. Here are some tips to help you get started:
1. Start with the basics: Before diving into more complex recipes, it's important to master the basics of cooking. This includes learning how to use a knife safely, how to measure ingredients, and how to cook different types of food.
2. Experiment with different cuisines: Trying out different cuisines can help you discover new flavors and techniques. You can start by trying out recipes from different countries or cultures, or you can experiment _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You have made your home in the digital world. ❌ _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! How about you? _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** Which name did I choose for my tortoise?
  **brain:** Your tortoise is named Fred. ❌ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he soon realized that he had gotten lost. He looked around and saw that he was surrounded by tall trees and bushes. He felt scared and confused, but he knew that he had to find his way back home.
He started walking in different directions, hoping to find a path or some landmarks to help him navigate his way back _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a brief tale about a badger who runs a bakery.
  **brain:** Once upon a time, there was a badger who lived in a cozy little cottage. He loved to bake delicious bread and pastries for his customers. One day, he decided to open his own bakery. He chose the name "Badger's Bakery" because he thought it sounded cute and fun.
The badger worked hard every day to make sure his customers were happy with their treats. He used fresh ingredients and baked everything from scratch. His customers loved his bread so much that they would come back again and again.
One day, a big storm came and flooded the bake _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a Digital Brain, which means you help people understand and use technology. ❌ _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! I remember your name is "U". ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my pony called?
  **brain:** I'm sorry, but I don't have access to your personal information. _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think open-plan offices can be a great way to foster collaboration and communication among employees. However, they can also be distracting and make it difficult for people to focus on their work. _[blend: B* not read, not fired]_
