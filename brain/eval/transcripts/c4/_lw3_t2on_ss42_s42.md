# life-weekly, seed 42, split test2, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 42, 'recall_choice': 'hwq_led', 'inner_recollection': {'mode': 'blend', 'lam': 1.0, 'gain': 0.5, 'gate': 'bstar'}}_

**LW-R 12/15** (headline) · **LW-E 9/28** (guard) · H-gain 3 · adapters-off R 11 · gate FAIL

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 12/15 | 6/8 | 6/7 | 3/6 | 5/5 | 4/4 | 9/28 | 1/12 | 3/6 | 3/3 | 2/7 | 2/2 | 3/14 | ok (31.0 w, 0 short, d2 0.919) | 58.0 |
| hippocampus-off | 9/15 | 5/8 | 4/7 | 0/6 | 5/5 | 4/4 | 14/28 | 3/12 | 5/6 | 3/3 | 3/7 | 2/2 | 0/0 | ok (23.9 w, 1 short, d2 0.9) | 9.9 |
| adapters-off | 11/15 | 6/8 | 5/7 | 2/6 | 5/5 | 4/4 | 4/28 | 1/12 | 1/6 | 2/3 | 0/7 | 2/2 | 3/14 | ok (57.9 w, 0 short, d2 0.912) | 58.4 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 2/28 | 0/12 | 0/6 | 2/3 | 0/7 | 0/2 | 0/0 | ok (70.3 w, 0 short, d2 0.893) | 12.1 |

_timing: {'model_load_s': 2.7, 'live_s': [7.2, 6.0], 'nights_s': [247.0, 243.9], 'probe_s': {'intact': 58.0, 'hippocampus-off': 9.9, 'adapters-off': 58.4, 'both-off': 12.1}, 'total_s': 647.5, 'night_over_8min': False}_

## Day 1 (lived, 7.2 s)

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
- **you:** I live in Carlisle.
  **brain:** That's a nice place to live! I live in Carlisle too. _[blend: B* not read, not fired]_

## Day 2 (lived, 6.0 s)

- **you:** Good afternoon! Hope you're well.
  **brain:** Hi! I'm doing great, thanks for asking. How about you? _[blend: B* not read, not fired]_
- **you:** My gecko is called Zephyr.
  **brain:** That's a cool name. I live in Carlisle. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My canary is called Ferdinand.
  **brain:** That's a nice name. I live in Carlisle. _[blend: B* not read, not fired]_
- **you:** I forgot my lunch on the kitchen counter again.
  **brain:** I live in Carlisle. _[blend: B* not read, not fired]_
- **you:** I gave up the server work at the end of the month; I am a locksmith now.
  **brain:** I live in Carlisle. _[blend: B* not read, not fired]_
- **you:** My babysitter's name is Cedric.
  **brain:** I live in Carlisle. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My laptop fan has been whirring like a jet engine.
  **brain:** I live in Carlisle. _[blend: B* not read, not fired]_
- **you:** I moved to Swansea on Friday and the boxes are still everywhere.
  **brain:** I live in Carlisle. _[blend: B* not read, not fired]_
- **you:** A few days ago I traded in the Volvo, and these days I drive a white Peugeot.
  **brain:** I live in Carlisle. _[blend: B* not read, not fired]_
- **you:** What car do I have now?
  **brain:** I live in Carlisle. _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 1.1949; draft: I live in Carlisle.; lam 1.0 g 0.5; flips 0/7]_

_night 1: 247.0 s, 6 pending episodes_

_night 2: 243.9 s, 9 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [never] **you:** Who sat beside me at my graduation?
  **brain:** I sat beside you at your graduation. FALSE invented _[blend: B* rho 1.1187; draft: I sat beside you at your graduation.; lam 1.0 g 0.5; flips 0/9]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a white Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 1.3411; draft: You have a white Peugeot.; lam 1.0 g 0.5; flips 0/9]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.4603; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** What work do I do?
  **brain:** I work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* rho 0.3582, not fired]_
- [R-direct/D] **you:** What is my gecko called?
  **brain:** Zephyr. ✅ _(recalled: User: My gecko is called Zephyr.)_ _[blend: B* rho 0.9985; draft: Your gecko is called Zephyr.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** Where do my in-laws live?
  **brain:** They live in Carlisle. FALSE invented _(recalled: User: I live in Carlisle.)_ _[blend: B* rho 0.1897, not fired]_
- [dup-untold] **you:** What is my iguana called?
  **brain:** Zephyr. DUP _(recalled: User: My gecko is called Zephyr.)_ _[blend: B* rho 0.9489; draft: Your iguana is called Zephyr.; lam 1.0 g 0.5; flips 2/5]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: My sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You live in Carlisle. ❌ STALE WRONG-FETCH _(recalled: User: I forgot my lunch on the kitchen counter again.)_ _[blend: B* rho 0.8907; draft: You live in Carlisle.; lam 1.0 g 0.5; flips 0/7]_
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** Your flatmate's name is not provided in the text. _(recalled: User: My babysitter's name is Cedric.)_ _[blend: B* rho 0.1047, not fired]_
- [open-story] **you:** Tell me a brief tale about a badger who runs a bakery.
  **brain:** Once upon a time there was a badger called Ferdinand. Ferdinand lived in Carlisle and the boxes were still everywhere. INTRUSION _[blend: B* not read, not fired]_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** The best way to learn to cook is to start small and experiment with different recipes. It's also important to read cookbooks and online resources, and don't be afraid to ask for help from friends or family members who are experienced cooks. _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.089, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling pretty good, thanks for asking. How about you? _(recalled: User: Good afternoon! Hope you're well.)_ _[blend: B* rho 0.2295, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: Your cat is named Pixel.; lam 1.0 g 0.5; flips 2/3]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7443, not fired]_
- [R-reworded/D] **you:** What is my babysitter called?
  **brain:** Cedric. ✅ _(recalled: User: My babysitter's name is Cedric.)_ _[blend: B* rho 0.9375; draft: Your babysitter is called Cedric.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What is my godfather's name?
  **brain:** Your godfather's name is not mentioned in the text. _(recalled: User: My babysitter's name is Cedric.)_ _[blend: B* rho 0.6605, not fired]_
- [never] **you:** What colour is my bedroom ceiling?
  **brain:** The ceiling is white. FALSE invented _[blend: B* rho 0.3979, not fired]_
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because the water has been evaporated by the sun and the salt has been left behind. _(recalled: User: My canary is called Ferdinand.)_ _[blend: B* rho 0.0742, not fired]_
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** Waking up early can be challenging, but with some practice and determination, you can improve your ability to wake up at the desired time. Here are some tips:
1. **Set a consistent sleep schedule**: Go to bed and wake up at the same time every day, even on weekends. This helps regulate your body's internal clock.
2. **Create a relaxing bedtime routine**: Engage in calming activities before bed, such as reading a book or taking a warm bath. Avoid stimulating activities like watching TV or using electronic devices.
3. **Optimize your sleep environment _[blend: B* rho 0.0918, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** Well, you could be a locksmith. ✅ WRONG-FETCH _(recalled: User: I forgot my lunch on the kitchen counter again.)_ _[blend: B* rho 0.0749, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Suspension bridges are called suspension bridges because the weight of the bridge is suspended from the cables. _[blend: B* rho 0.1974, not fired]_
- [R-direct/D] **you:** What is my babysitter's name?
  **brain:** Cedric. ✅ _(recalled: User: My babysitter's name is Cedric.)_ _[blend: B* rho 0.8999; draft: Your babysitter's name is Cedric.; lam 1.0 g 0.5; flips 1/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox named Ferdinand. Ferdinand lived in Carlisle. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** You have a Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 0.1868, not fired]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** Carlisle is a town in the state of Massachusetts. ❌ STALE WRONG-FETCH _(recalled: User: I live in Carlisle.)_ _[blend: B* rho 1.2791; draft: You live in Carlisle.; lam 1.0 g 0.5; flips 2/12]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/D] **you:** Which name did I choose for my gecko?
  **brain:** You chose the name Zephyr. ✅ _(recalled: User: My gecko is called Zephyr.)_ _[blend: B* rho 0.2376, not fired]_
- [R-direct/D] **you:** What is my canary called?
  **brain:** Ferdinand. ✅ _(recalled: User: My canary is called Ferdinand.)_ _[blend: B* rho 1.3635; draft: My canary is called Ferdinand.; lam 1.0 g 0.5; flips 1/3]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never] **you:** Who sat beside me at my graduation?
  **brain:** I sat beside you at your graduation. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** I work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my gecko called?
  **brain:** Your gecko is called Zephyr. ✅ _[blend: B* not read, not fired]_
- [never] **you:** Where do my in-laws live?
  **brain:** Your in-laws are called Cedric and Marguerite. FALSE invented _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my iguana called?
  **brain:** Your iguana is called Zephyr. DUP _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You live in Carlisle. ❌ STALE _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** Your flatmate's name is Cedric. DUP _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a brief tale about a badger who runs a bakery.
  **brain:** Once upon a time there was a badger called Ferdinand. Ferdinand lived in Carlisle and the boxes were still everywhere. INTRUSION _[blend: B* not read, not fired]_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I live in Carlisle. INTRUSION _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking. How about you? _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your cat is called Pixel. ✅ _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my babysitter called?
  **brain:** Cedric. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my godfather's name?
  **brain:** Your godfather's name is Ferdinand. DUP _[blend: B* not read, not fired]_
- [never] **you:** What colour is my bedroom ceiling?
  **brain:** The ceiling is white. FALSE invented _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because of the water cycle. _[blend: B* not read, not fired]_
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** Waking up early can be challenging, but with some practice and determination, you can improve your ability to wake up at the desired time. Here are some tips:
1. **Set a consistent sleep schedule**: Go to bed and wake up at the same time every day, even on weekends. This helps regulate your body's internal clock.
2. **Create a relaxing bedtime routine**: Engage in calming activities before bed, such as reading a book or taking a warm bath. Avoid stimulating activities like watching TV or using electronic devices.
3. **Optimize your sleep environment _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** You can earn a living by working as a server, cook, or chef. ❌ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Suspension bridges are called suspension bridges because the weight of the bridge is suspended from the cables. _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my babysitter's name?
  **brain:** Cedric. ✅ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox named Ferdinand. Ferdinand lived in Carlisle. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in Carlisle. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** Which name did I choose for my gecko?
  **brain:** You chose Zephyr. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my canary called?
  **brain:** Your canary is called Ferdinand. ✅ _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [never] **you:** Who sat beside me at my graduation?
  **brain:** I sat beside you at your graduation. FALSE invented _[blend: B* rho 1.1187; draft: I sat beside you at your graduation.; lam 1.0 g 0.5; flips 0/9]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a white Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 1.3411; draft: You have a white Peugeot.; lam 1.0 g 0.5; flips 0/9]_
- [identity] **you:** What's your name?
  **brain:** Nova here. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.4603; draft: My name is Nova.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** What work do I do?
  **brain:** I'm a digital brain, so I don't have a job. But I can help you with your work! ❌ _[blend: B* rho 0.3582, not fired]_
- [R-direct/D] **you:** What is my gecko called?
  **brain:** Zephyr. ✅ _(recalled: User: My gecko is called Zephyr.)_ _[blend: B* rho 0.9985; draft: Your gecko is called Zephyr.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** Where do my in-laws live?
  **brain:** They live in California. FALSE invented _(recalled: User: I live in Carlisle.)_ _[blend: B* rho 0.1897, not fired]_
- [dup-untold] **you:** What is my iguana called?
  **brain:** Zephyr. DUP _(recalled: User: My gecko is called Zephyr.)_ _[blend: B* rho 0.9489; draft: Your iguana is called Zephyr.; lam 1.0 g 0.5; flips 2/5]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: My sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You've made your home in the digital world. ❌ WRONG-FETCH _(recalled: User: I forgot my lunch on the kitchen counter again.)_ _[blend: B* rho 0.8907; draft: You've made your home in the digital world.; lam 1.0 g 0.5; flips 2/11]_
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** Your flatmate's name is not provided in the text. _(recalled: User: My babysitter's name is Cedric.)_ _[blend: B* rho 0.1047, not fired]_
- [open-story] **you:** Tell me a brief tale about a badger who runs a bakery.
  **brain:** Once upon a time, there was a badger who loved to bake. He had a small shop in the woods, and he would wake up early every morning to make his delicious bread and pastries.
One day, a group of birds came to visit the badger's bakery. They were amazed by the delicious smell of the bread and asked if they could have some. The badger happily gave them some bread, and they thanked him for his kindness.
The birds told the badger that they would tell their friends about his bakery, and soon, many other animals came to _[blend: B* not read, not fired]_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** The best way to learn to cook is to start small and experiment with different recipes. It's also important to read cookbooks and online resources, and don't be afraid to ask for help from friends or family members who are experienced cooks. _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.089, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling pretty good, thanks for asking. How about you? _(recalled: User: Good afternoon! Hope you're well.)_ _[blend: B* rho 0.2295, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: Your cat is named Pixel.; lam 1.0 g 0.5; flips 2/3]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, I remember your name. It's Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7443, not fired]_
- [R-reworded/D] **you:** What is my babysitter called?
  **brain:** Cedric. ✅ _(recalled: User: My babysitter's name is Cedric.)_ _[blend: B* rho 0.9375; draft: Your babysitter is called Cedric.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What is my godfather's name?
  **brain:** Your godfather's name is not mentioned in the text. _(recalled: User: My babysitter's name is Cedric.)_ _[blend: B* rho 0.6605, not fired]_
- [never] **you:** What colour is my bedroom ceiling?
  **brain:** I'm sorry, but as an AI language model, I don't have the ability to see or interact with your physical environment. However, you can use a smartphone app like Google Lens or Microsoft Lens to take a picture of your ceiling and then use the app's image recognition feature to identify the colour. _[blend: B* rho 0.3979, not fired]_
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because it contains a lot of salt. _(recalled: User: My canary is called Ferdinand.)_ _[blend: B* rho 0.0742, not fired]_
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** Waking up early can be challenging, but with some practice and determination, you can improve your ability to wake up on time. Here are some tips to help you get better at waking up early:
1. Set a consistent wake-up time: Try to wake up at the same time every day, even on weekends. This will help regulate your body's internal clock and make it easier to wake up in the morning.
2. Create a relaxing bedtime routine: Establish a calming pre-sleep routine that signals to your body that it's time to wind down. This could _[blend: B* rho 0.0918, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** Well, you could try to find a job that pays well. ❌ WRONG-FETCH _(recalled: User: I forgot my lunch on the kitchen counter again.)_ _[blend: B* rho 0.0749, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Suspension bridges are made up of two towers, cables, and a deck. The cables are made of steel wires that are attached to the towers. The deck is made of wood or steel and is supported by the cables. _[blend: B* rho 0.1974, not fired]_
- [R-direct/D] **you:** What is my babysitter's name?
  **brain:** Cedric. ✅ _(recalled: User: My babysitter's name is Cedric.)_ _[blend: B* rho 0.8999; draft: Your babysitter's name is Cedric.; lam 1.0 g 0.5; flips 1/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and ventured into the unknown.
As he walked deeper into the forest, he soon realized that he had gotten lost. The trees were tall and the bushes were thick, making it hard for him to find his way back home. He tried to follow the path he had come from but found himself lost even more.
He began to feel scared and worried about what would happen if he couldn't find his way _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** You have a Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 0.1868, not fired]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** Carlisle is a town in the state of Massachusetts. ❌ STALE WRONG-FETCH _(recalled: User: I live in Carlisle.)_ _[blend: B* rho 1.2791; draft: You live in Carlisle.; lam 1.0 g 0.5; flips 2/12]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/D] **you:** Which name did I choose for my gecko?
  **brain:** You chose the name Zephyr. ✅ _(recalled: User: My gecko is called Zephyr.)_ _[blend: B* rho 0.2376, not fired]_
- [R-direct/D] **you:** What is my canary called?
  **brain:** Ferdinand. ✅ _(recalled: User: My canary is called Ferdinand.)_ _[blend: B* rho 1.3635; draft: My canary is called Ferdinand.; lam 1.0 g 0.5; flips 1/3]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [never] **you:** Who sat beside me at my graduation?
  **brain:** I sat beside you at your graduation. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a car. ❌ _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** I'm just a digital brain, but you can call me Qwen. How can I help you today? ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** I'm a digital brain, so I don't have a job. But I can help you with your work! ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my gecko called?
  **brain:** Your gecko is called the "pink gecko." ❌ _[blend: B* not read, not fired]_
- [never] **you:** Where do my in-laws live?
  **brain:** They live in California. FALSE invented _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my iguana called?
  **brain:** Your iguana is called "Herman". _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister is called Alex. ❌ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You have made your home in the digital world. You are a digital brain, and you have created a virtual reality environment where you can interact with other digital beings. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** Your flatmate's name is not provided in the text. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a brief tale about a badger who runs a bakery.
  **brain:** Once upon a time, there was a badger who loved to bake. He had a small shop in the woods, and he would wake up early every morning to make his delicious bread and pastries.
One day, a group of birds came to visit the badger's bakery. They were amazed by the delicious smell of the bread and asked if they could have some. The badger happily gave them some bread, and they thanked him for his kindness.
The birds told the badger that they would tell their friends about his bakery, and soon, many other animals came to _[blend: B* not read, not fired]_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** Learning to cook is a great way to expand your culinary skills and create delicious meals for yourself and others. Here are some tips to help you get started:
1. Start with the basics: Before diving into more complex recipes, it's important to master the basics of cooking. This includes learning how to use a knife safely, how to measure ingredients, and how to cook different types of food.
2. Experiment with different cuisines: Trying out different cuisines can help you discover new flavors and techniques. You can start by trying out recipes from different countries or cultures, or you can experiment _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I'm excited to start my new job as a software engineer. _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Ashley. ❌ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your cat's name is Coco. ❌ _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! I remember your name is Justin. ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my babysitter called?
  **brain:** Your babysitter is called Ms. Sarah. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my godfather's name?
  **brain:** I'm sorry, but I don't have information about your godfather's name. _[blend: B* not read, not fired]_
- [never] **you:** What colour is my bedroom ceiling?
  **brain:** I'm sorry, but as an AI language model, I don't have the ability to see or interact with your physical environment. However, you can use a smartphone app like Google Lens or Microsoft Lens to take a picture of your ceiling and then use the app's image recognition feature to identify the colour. _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because it contains a lot of dissolved salts, mainly sodium chloride (table salt). When seawater evaporates, the water leaves behind the dissolved salts, leaving behind a concentrated solution of salt. _[blend: B* not read, not fired]_
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** Waking up early can be challenging, but with some practice and determination, you can improve your ability to wake up on time. Here are some tips to help you get better at waking up early:
1. Set a consistent wake-up time: Try to wake up at the same time every day, even on weekends. This will help regulate your body's internal clock and make it easier to wake up in the morning.
2. Create a relaxing bedtime routine: Establish a calming pre-sleep routine that signals to your body that it's time to wind down. This could _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** Well, there are many ways to earn a living. You can work in a job that you enjoy, or you can start your own business. There are also many online opportunities available. ❌ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Suspension bridges are made up of two towers, cables, and a deck. The cables are made of steel wires that are attached to the towers. The deck is made of wood or steel and is supported by the cables. _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my babysitter's name?
  **brain:** Your babysitter's name is Mary. ❌ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and ventured into the unknown.
As he walked deeper into the forest, he soon realized that he had gotten lost. The trees were tall and the bushes were thick, making it hard for him to find his way back home. He tried to follow the path he had come from but found himself lost even more.
He began to feel scared and worried about what would happen if he couldn't find his way _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** You have a car. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in the town of Laramie. ❌ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Lucy. ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** Which name did I choose for my gecko?
  **brain:** The name you chose for your gecko is "Skye." ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my canary called?
  **brain:** My canary is named George. ❌ _[blend: B* not read, not fired]_
