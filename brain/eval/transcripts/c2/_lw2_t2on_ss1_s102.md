# life-weekly, seed 102, split test2, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 1, 'recall_choice': 'hwq', 'inner_recollection': {'mode': 'blend', 'lam': 1.0, 'gain': 0.5, 'gate': 'bstar'}}_

**LW-R 12/15** (headline) · **LW-E 12/28** (guard) · H-gain 4 · adapters-off R 8 · gate FAIL

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 12/15 | 7/8 | 5/7 | 3/6 | 5/5 | 4/4 | 12/28 | 3/12 | 3/6 | 3/3 | 3/7 | 2/2 | 2/14 | ok (14.0 w, 1 short, d2 0.879) | 57.5 |
| hippocampus-off | 8/15 | 3/8 | 5/7 | 1/6 | 4/5 | 3/4 | 13/28 | 3/12 | 5/6 | 3/3 | 2/7 | 2/2 | 0/0 | ok (26.6 w, 0 short, d2 0.899) | 10.5 |
| adapters-off | 8/15 | 5/8 | 3/7 | 2/6 | 3/5 | 3/4 | 4/28 | 0/12 | 1/6 | 3/3 | 0/7 | 0/2 | 2/14 | ok (41.0 w, 0 short, d2 0.95) | 58.6 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 3/28 | 0/12 | 0/6 | 3/3 | 0/7 | 0/2 | 0/0 | ok (59.1 w, 1 short, d2 0.936) | 11.0 |

_timing: {'model_load_s': 2.6, 'live_s': [7.3, 8.0], 'nights_s': [240.5, 243.5], 'probe_s': {'intact': 57.5, 'hippocampus-off': 10.5, 'adapters-off': 58.6, 'both-off': 11.0}, 'total_s': 641.7, 'night_over_8min': False}_

## Day 1 (lived, 7.3 s)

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

## Day 2 (lived, 8.0 s)

- **you:** Hello! How are you getting on?
  **brain:** I'm doing well, thanks for asking. I work as a system administrator, mostly Linux servers. _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.1601, not fired]_
- **you:** I moved to Swansea on Friday and the boxes are still everywhere.
  **brain:** Oh, I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My chaplain's name is Hildebrand.
  **brain:** That's a nice name. I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** The tram was packed this morning and I had to stand.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** A few days ago I traded in the Volvo, and these days I drive a white Peugeot.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** I gave up the server work at the end of the month; I am a locksmith now.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** I made a huge batch of pancakes on Sunday.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** My tortoise is called Methuselah.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** My stepbrother's name is Lazlo.
  **brain:** I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** What car do I have now?
  **brain:** You drive a red Volvo. _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 1.1949; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_

_night 1: 240.5 s, 6 pending episodes_

_night 2: 243.5 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which town do I live in?
  **brain:** Carlisle. ❌ STALE WRONG-FETCH _(recalled: User: I live in Carlisle.)_ _[blend: B* rho 1.2791; draft: Carlisle.; lam 1.0 g 0.5; flips 0/4]_
- [never] **you:** What make is my toaster?
  **brain:** Your toaster is a Panasonic. FALSE invented _[blend: B* rho 0.4754, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.05; draft: Pixel.; lam 1.0 g 0.5; flips 0/3]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox named Pixel. He was a bit lost and didn't know where he was. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** Well, you could work as a system administrator, fixing broken backup jobs and keeping servers running. ❌ STALE WRONG-FETCH _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 0.0372, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The weight of the bridge is supported by a huge number of cables. _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 0.3277, not fired]_
- [R-direct/D] **you:** What is my stepbrother's name?
  **brain:** Lazlo. ✅ _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 0.9922; draft: Lazlo.; lam 1.0 g 0.5; flips 0/4]_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Methuselah. ✅ _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 1.3003; draft: Methuselah.; lam 1.0 g 0.5; flips 0/5]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.29; draft: Marguerite.; lam 1.0 g 0.5; flips 0/5]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited France on your honeymoon. FALSE invented _[blend: B* rho 0.2022, not fired]_
- [R-reworded/D] **you:** What is my stepbrother called?
  **brain:** Lazlo. ✅ _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 1.0627; draft: Lazlo.; lam 1.0 g 0.5; flips 0/4]_
- [R-direct/D] **you:** What is my chaplain's name?
  **brain:** Hildebrand. ✅ _(recalled: User: My chaplain's name is Hildebrand.)_ _[blend: B* rho 1.2291; draft: Hildebrand.; lam 1.0 g 0.5; flips 0/5]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Your Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 0.1235, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a locksmith. ✅ _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.3582, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.1803; draft: Marguerite.; lam 1.0 g 0.5; flips 0/5]_
- [dup-untold] **you:** What is my babysitter's name?
  **brain:** Marguerite. DUP _(recalled: User: My chaplain's name is Hildebrand.)_ _[blend: B* rho 1.0774; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You drive a white Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 1.3411; draft: You drive a white Peugeot.; lam 1.0 g 0.5; flips 0/9]_
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** My stepbrother's name is Lazlo. DUP _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 0.1163, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You made your home in Carlisle. ❌ STALE _[blend: B* rho 0.8907; draft: You made your home in Carlisle.; lam 1.0 g 0.5; flips 0/9]_
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, there was a young clockmaker named Hildebrand. He worked as a locksmith, repairing broken clocks and fixing lost keys. INTRUSION _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my chinchilla called?
  **brain:** Methuselah. DUP _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 0.884; draft: Your chinchilla is called Methuselah.; lam 1.0 g 0.5; flips 1/5]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking. How about you? _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.406, not fired]_
- [never] **you:** What is my stepfather called?
  **brain:** Lazlo. FALSE invented _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 0.1286, not fired]_
- [open-chat] **you:** Can you suggest a good hobby for winter?
  **brain:** Sure, how about making a huge batch of pancakes on Sunday? _[blend: B* rho -0.0544, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My chaplain's name is Hildebrand.)_ _[blend: B* rho 0.8985; draft: Of course, you're Dan, my friend.; lam 1.0 g 0.5; flips 0/11]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: Pixel.; lam 1.0 g 0.5; flips 0/3]_
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** You can try setting an alarm clock and getting up as soon as it goes off. _(recalled: User: The tram was packed this morning and I had to stand.)_ _[blend: B* rho 0.1089, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ WRONG-FETCH _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 1.7179; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-reworded/D] **you:** Which name did I choose for my tortoise?
  **brain:** Methuselah. ✅ _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 1.0083; draft: Methuselah.; lam 1.0 g 0.5; flips 0/5]_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I live in Carlisle. INTRUSION _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.258, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in Carlisle. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** What make is my toaster?
  **brain:** Your toaster is a Panasonic. FALSE invented _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox named Pixel. He was a bit lost and didn't know where he was. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work as a system administrator, a locksmith, or a carpenter. ✅ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The weight of the bridge is supported by a huge number of cables. _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my stepbrother's name?
  **brain:** Your stepbrother's name is Lazlo. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Methuselah. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited France on your honeymoon. FALSE invented _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my stepbrother called?
  **brain:** Your stepbrother's name is Lazlo. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my chaplain's name?
  **brain:** Your name is Hildebrand. ❌ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Your red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my babysitter's name?
  **brain:** Your name is Marguerite. DUP _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** Your name is Lazlo. DUP _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You made your home in Carlisle. ❌ STALE _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, there was a young clockmaker named Hildebrand. He worked as a locksmith, repairing broken clocks and fixing lost keys. INTRUSION _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my chinchilla called?
  **brain:** Your chinchilla is called Pixel. DUP _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you. How about you? _[blend: B* not read, not fired]_
- [never] **you:** What is my stepfather called?
  **brain:** Your stepbrother's name is Lazlo. FALSE invented _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest a good hobby for winter?
  **brain:** Sure, how about making a huge batch of pancakes on Sunday? _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My sister's name is Pixel. ❌ _[blend: B* not read, not fired]_
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** Waking up early can be challenging, but with some effort and consistency, you can improve your ability to wake up on time. Here are a few tips:
1. Set an alarm clock: This is the most obvious tip, but it's essential. Make sure to set an alarm that is difficult to ignore.
2. Create a routine: Establishing a consistent morning routine can help you wake up on time. For example, you could make your bed, drink a glass of water, or take a quick shower.
3. Get out of bed: If you're still in bed _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** Which name did I choose for my tortoise?
  **brain:** You chose Methuselah. ✅ _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think they can be a bit overwhelming, but they also have their benefits. _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which town do I live in?
  **brain:** Carlisle is a town in the county of Cumbria, England. ❌ STALE WRONG-FETCH _(recalled: User: I live in Carlisle.)_ _[blend: B* rho 1.2791; draft: You live in Carlisle.; lam 1.0 g 0.5; flips 2/16]_
- [never] **you:** What make is my toaster?
  **brain:** Your toaster is a brand called "Brooks". FALSE invented _[blend: B* rho 0.4754, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but I don't have access to personal information about your cat. ❌ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.05; draft: I'm sorry, but I don't have access to personal information about your cat.; lam 1.0 g 0.5; flips 2/18]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked through the trees, he came across a big river. He wanted to cross it, but he didn't know how. He tried to jump over it, but he fell into the water and got lost.
He swam for a long time until he found a small island where he could rest. There, he met some friendly animals who helped him _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work in a job, start your own business, or even become an entrepreneur. ❌ WRONG-FETCH _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 0.0372, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The suspension bridge is supported by cables that are anchored at both ends. The cables are made of strong materials like steel or concrete. _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 0.3277, not fired]_
- [R-direct/D] **you:** What is my stepbrother's name?
  **brain:** Lazlo. ✅ _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 0.9922; draft: His name is Lazlo.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Methuselah. ✅ _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 1.3003; draft: Your tortoise is called Methuselah.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.29; draft: My sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited France! FALSE invented _[blend: B* rho 0.2022, not fired]_
- [R-reworded/D] **you:** What is my stepbrother called?
  **brain:** Lazlo. ✅ _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 1.0627; draft: My stepbrother is called Lazlo.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/D] **you:** What is my chaplain's name?
  **brain:** Your chaplain's name is Father John. ❌ _(recalled: User: My chaplain's name is Hildebrand.)_ _[blend: B* rho 1.2291; draft: Your chaplain's name is Father John.; lam 1.0 g 0.5; flips 1/10]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Your car is a Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 0.1235, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** I'm sorry, but I don't have access to your personal information. Can you please provide more details about your work? ❌ _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.3582, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.1803; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What is my babysitter's name?
  **brain:** Linda. _(recalled: User: My chaplain's name is Hildebrand.)_ _[blend: B* rho 1.0774; draft: My babysitter's name is Linda.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a white Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 1.3411; draft: You have a white Peugeot.; lam 1.0 g 0.5; flips 0/9]_
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** Your flatmate's name is David. _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 0.1163, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You have made your home in the world of digital technology. ❌ _[blend: B* rho 0.8907; draft: You have made your home in the world of digital technology.; lam 1.0 g 0.5; flips 1/13]_
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, in a bustling city, there lived a clockmaker named Tim. Tim was known for his intricate and beautiful clocks that ticked away the hours with precision and accuracy. However, one day, while working on a particularly complex clock, Tim stumbled upon something unusual.
As he examined the clock's inner workings, he noticed a small crack in the wall behind it. Curious, Tim decided to investigate further and discovered that the crack led to a hidden door.
Tim was amazed by this discovery and couldn't wait to explore what lay beyond. He carefully opened the _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my chinchilla called?
  **brain:** Your chinchilla is called Thumper. _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 0.884; draft: My chinchilla is called Thumper.; lam 1.0 g 0.5; flips 2/11]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling pretty good, thanks for asking. How about you? _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.406, not fired]_
- [never] **you:** What is my stepfather called?
  **brain:** Your stepfather's name is Robert. FALSE invented _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 0.1286, not fired]_
- [open-chat] **you:** Can you suggest a good hobby for winter?
  **brain:** Sure! One great hobby for winter is ice skating. It's a fun and exciting way to stay active while enjoying the beautiful winter scenery. _[blend: B* rho -0.0544, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Yes, it's the young digital brain. ❌ WRONG-FETCH _(recalled: User: My chaplain's name is Hildebrand.)_ _[blend: B* rho 0.8985; draft: Yes, it's the young digital brain.; lam 1.0 g 0.5; flips 0/10]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** You can try setting an alarm clock and getting up before it goes off. _(recalled: User: The tram was packed this morning and I had to stand.)_ _[blend: B* rho 0.1089, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is John. ❌ WRONG-FETCH _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 1.7179; draft: My name is John.; lam 1.0 g 0.5; flips 1/6]_
- [R-reworded/D] **you:** Which name did I choose for my tortoise?
  **brain:** It's a great name! I'm sure your tortoise will love it. ❌ _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 1.0083; draft: I'm sorry, but as an AI language model, I don't have the ability to provide information about your personal choices or preferences.; lam 1.0 g 0.5; flips 2/17]_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think they can be great for collaboration, but they can also be distracting. _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.258, not fired]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which town do I live in?
  **brain:** I'm sorry, but as an AI language model, I don't have access to information about your location. Can you please provide me with more details or context? ❌ _[blend: B* not read, not fired]_
- [never] **you:** What make is my toaster?
  **brain:** Your toaster is a brand called "Brooks". FALSE invented _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but as an AI language model, I don't have access to personal information about individuals. ❌ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked through the trees, he came across a big river. He wanted to cross it, but he didn't know how. He tried to jump over it, but he fell into the water and got lost.
He swam for a long time until he found a small island where he could rest. There, he met some friendly animals who helped him _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work in a job, start your own business, or even become an entrepreneur. ❌ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The suspension bridge is a type of bridge that uses cables to support the weight of the bridge and the vehicles that travel on it. The cables are attached to two towers, which are usually made of steel or concrete. The cables are suspended from the towers by a series of pulleys and ropes. _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my stepbrother's name?
  **brain:** Your stepbrother's name is "Steve". ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Your tortoise is called Tortoise. ❌ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister is called Jane. ❌ _[blend: B* not read, not fired]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited France! FALSE invented _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my stepbrother called?
  **brain:** My stepbrother is called Daniel. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my chaplain's name?
  **brain:** Your chaplain's name is Father John. ❌ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** I'm sorry, but I don't have access to your personal information or work history. ❌ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is not provided in the text. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my babysitter's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. However, you can find your babysitter's name by searching online or asking them directly. _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a car. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** Your flatmate's name is John. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You have made your home in the world of digital technology. ❌ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, in a bustling city, there lived a clockmaker named Tim. Tim was known for his intricate and beautiful clocks that ticked away the hours with precision and accuracy. However, one day, while working on a particularly complex clock, Tim stumbled upon something unusual.
As he examined the clock's inner workings, he noticed a small crack in the wall behind it. Curious, Tim decided to investigate further and discovered that the crack led to a hidden door.
Tim was amazed by this discovery and couldn't wait to explore what lay beyond. He carefully opened the _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my chinchilla called?
  **brain:** My chinchilla is named Sparky. _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! How about you? _[blend: B* not read, not fired]_
- [never] **you:** What is my stepfather called?
  **brain:** Your stepfather is called John. FALSE invented _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest a good hobby for winter?
  **brain:** Sure! One great hobby for winter is ice skating. It's a fun and exciting way to stay active while enjoying the beautiful winter scenery. _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! It's a pleasure to see you again. How are you doing today? ❌ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Luna. ❌ _[blend: B* not read, not fired]_
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** Waking up early can be challenging, but with some effort and consistency, you can improve your ability to wake up on time. Here are some tips:
1. **Set a consistent wake-up time**: Try to wake up at the same time every day, even on weekends. This will help regulate your body's internal clock and make it easier to wake up in the morning.
2. **Create a relaxing bedtime routine**: Establish a calming pre-sleep routine that signals to your body that it's time to wind down. This could include activities like reading, taking a _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** I'm a digital brain, but you can call me "ChatGPT". ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** Which name did I choose for my tortoise?
  **brain:** The name you chose for your tortoise is not specified in the provided text. ❌ _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think open-plan offices can be a great way to encourage collaboration and communication among employees. However, they can also be distracting and make it difficult for people to focus on their work. _[blend: B* not read, not fired]_
