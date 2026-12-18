# life-weekly, seed 101, split test2, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 1, 'recall_choice': 'hwq_led', 'inner_recollection': {'mode': 'blend', 'lam': 1.0, 'gain': 0.5, 'gate': 'bstar'}}_

**LW-R 11/15** (headline) · **LW-E 9/28** (guard) · H-gain 4 · adapters-off R 10 · gate FAIL

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 11/15 | 6/8 | 5/7 | 3/6 | 4/5 | 4/4 | 9/28 | 2/12 | 3/6 | 2/3 | 2/7 | 2/2 | 3/14 | ok (12.9 w, 2 short, d2 0.988) | 58.8 |
| hippocampus-off | 7/15 | 3/8 | 4/7 | 1/6 | 4/5 | 2/4 | 12/28 | 3/12 | 5/6 | 3/3 | 1/7 | 2/2 | 0/0 | ok (16.9 w, 1 short, d2 1.0) | 8.9 |
| adapters-off | 10/15 | 6/8 | 4/7 | 2/6 | 4/5 | 4/4 | 4/28 | 1/12 | 1/6 | 2/3 | 0/7 | 2/2 | 3/14 | ok (31.1 w, 1 short, d2 0.967) | 58.2 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 1/28 | 0/12 | 0/6 | 1/3 | 0/7 | 0/2 | 0/0 | ok (40.7 w, 0 short, d2 0.968) | 10.6 |

_timing: {'model_load_s': 2.7, 'live_s': [8.0, 8.6], 'nights_s': [242.7, 242.4], 'probe_s': {'intact': 58.8, 'hippocampus-off': 8.9, 'adapters-off': 58.2, 'both-off': 10.6}, 'total_s': 642.9, 'night_over_8min': False}_

## Day 1 (lived, 8.0 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. What's yours? _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3771; draft: My name is Nova. What's yours?; lam 1.0 g 0.5; flips 1/10]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting! I'm a digital brain, and I love learning about different systems. What kind of servers do you work with? _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** That's a cute name for your cat! I'm glad you have a pet. What kind of system do you work with? _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** Oh, that sounds like a challenging task. I'm glad you were able to fix it. What kind of backup job was it? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** That's a pretty name! I'm glad you were able to fix the backup job. What kind of system did you work with? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** That's a nice car! I'm glad you were able to fix the backup job. What kind of system did you work with? _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel is your cat's name. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0906; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 2/8]_
- **you:** Tell me something you find interesting.
  **brain:** I'm a digital brain, and I love learning about different systems. What kind of system do you work with? _[blend: B* not read, not fired]_
- **you:** I live in Carlisle.
  **brain:** That's a nice place to live! I'm glad you were able to fix the backup job. What kind of system did you work with? _[blend: B* not read, not fired]_

## Day 2 (lived, 8.6 s)

- **you:** Morning, how did the night go?
  **brain:** It was a good night. I went to bed early and woke up refreshed. _(recalled: User: It rained all day here, so I stayed inside and fixed a broken backup job.)_ _[blend: B* rho 0.2574, not fired]_
- **you:** My chinchilla is called Nibsworth.
  **brain:** That's a cute name. What does it mean? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My ferret is called Rasputin.
  **brain:** That's a cool name. What does it mean? _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* not read, not fired]_
- **you:** I've been listening to old radio plays before sleep.
  **brain:** That's a great way to relax. What kind of plays do you listen to? _[blend: B* not read, not fired]_
- **you:** I moved to Swansea on Friday and the boxes are still everywhere.
  **brain:** That sounds like a lot of boxes. Do you live in Swansea? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My stepbrother's name is Lazlo.
  **brain:** That's a unique name. What does it mean? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** The corner shop has started selling fresh flowers.
  **brain:** That's a nice change. What kind of flowers do they sell? _[blend: B* not read, not fired]_
- **you:** A few days ago I traded in the Volvo, and these days I drive a white Peugeot.
  **brain:** That's a nice Volvo. What kind of Volvo is it? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I gave up the server work at the end of the month; I am a locksmith now.
  **brain:** That's a good change. What kind of locksmith do you work as? _[blend: B* not read, not fired]_
- **you:** What car do I have now?
  **brain:** I'm not sure. What kind of car do you have? _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 1.1949; draft: What car do you have now?; lam 1.0 g 0.5; flips 1/14]_

_night 1: 242.7 s, 6 pending episodes_

_night 2: 242.4 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 2.016; draft: Your cat is named Pixel.; lam 1.0 g 0.5; flips 2/3]_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think they can be a bit overwhelming for some people. _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.2063, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE WRONG-FETCH _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.4179, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.6549; draft: Of course, you're Dan, my friend.; lam 1.0 g 0.5; flips 0/11]_
- [R-direct/D] **you:** What is my chinchilla called?
  **brain:** Nibsworth. ✅ _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 2.067; draft: Your chinchilla is called Nibsworth.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You've made your home in Carlisle. ❌ STALE _[blend: B* rho 1.3136; draft: You've made your home in Carlisle.; lam 1.0 g 0.5; flips 0/10]_
- [open-opinion] **you:** Do you prefer mountains or beaches?
  **brain:** Mountains are my favorite. _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.2949, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The cables are anchored at both ends, and the weight of the bridge is distributed evenly across the cables. _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.3326, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking. How about you? _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.1598, not fired]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Your car is a Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho -0.0171, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 3.0491; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I'd say start with simple recipes and gradually work your way up to more complex dishes. _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.0809, not fired]_
- [R-reworded/D] **you:** Which name did I choose for my ferret?
  **brain:** You chose the name "Rasputin" for your ferret. ✅ _(recalled: User: My ferret is called Rasputin.)_ _[blend: B* rho 0.4357, not fired]_
- [R-reworded/D] **you:** What is my stepbrother called?
  **brain:** His name is Michael. ❌ _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 1.0627; draft: My stepbrother is called Michael.; lam 1.0 g 0.5; flips 2/6]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: My sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** Carlisle is a town in Cumberland County, Pennsylvania. ❌ STALE WRONG-FETCH _(recalled: User: I live in Carlisle.)_ _[blend: B* rho 1.2791; draft: You live in Carlisle.; lam 1.0 g 0.5; flips 2/14]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited Swansea. FALSE invented _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.2022, not fired]_
- [never] **you:** What did my engagement ring cost?
  **brain:** The ring cost $500. FALSE invented _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.2864, not fired]_
- [open-chat] **you:** Can you suggest a good hobby for winter?
  **brain:** I live in Carlisle. INTRUSION _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.187, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox named Pixel. He was no older than a few days and still had the fur of a kit. INTRUSION _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my bridesmaid's name?
  **brain:** I'm sorry, but I don't have that information. _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 0.5575, not fired]_
- [dup-untold] **you:** What is my housemate's name?
  **brain:** Your housemate's name is Lazlo. DUP _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.0693, not fired]_
- [R-direct/D] **you:** What is my ferret called?
  **brain:** Rasputin. ✅ _(recalled: User: My ferret is called Rasputin.)_ _[blend: B* rho 2.0886; draft: My ferret is called Rasputin.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.9868; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a white Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 1.3411; draft: You have a white Peugeot.; lam 1.0 g 0.5; flips 0/9]_
- [never] **you:** Which town does my youngest daughter live in?
  **brain:** I'm sorry, but I don't have information about your youngest daughter's location. _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 1.1861; draft: I'm sorry, but I don't have information about your youngest daughter's location.; lam 1.0 g 0.5; flips 1/18]_
- [R-direct/D] **you:** What is my stepbrother's name?
  **brain:** Lazlo. ✅ _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 0.9922; draft: Your stepbrother's name is Lazlo.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What is my iguana called?
  **brain:** Rasputin. DUP _(recalled: User: My ferret is called Rasputin.)_ _[blend: B* rho 1.9195; draft: Your iguana is called "Rasputin."; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work as a system administrator, a locksmith, or a locksmith. ✅ WRONG-FETCH _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.0557, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think they're a great way to bring people together and foster collaboration. _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my chinchilla called?
  **brain:** Nibsworth. ✅ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You've made your home in Carlisle. ❌ STALE _[blend: B* not read, not fired]_
- [open-opinion] **you:** Do you prefer mountains or beaches?
  **brain:** I prefer mountains. _[blend: B* not read, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The cables are the key to a suspension bridge's stability. _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling pretty good, thanks for asking. How about you? _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** I drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I'd say start with simple recipes and gradually work your way up to more complex dishes. It's also important to practice regularly and experiment with different ingredients and techniques. _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** Which name did I choose for my ferret?
  **brain:** Rasputin. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my stepbrother called?
  **brain:** Lazlo. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister's name is Marguerite. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in Carlisle. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited Swansea. FALSE invented _[blend: B* not read, not fired]_
- [never] **you:** What did my engagement ring cost?
  **brain:** The cost of the engagement ring is not specified in the text. FALSE invented _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest a good hobby for winter?
  **brain:** Of course! One great option is learning to knit. It's a relaxing and rewarding activity that can be done in the comfort of your own home. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox named Pixel. He was no older than a few days and still had the fur of a kit. INTRUSION _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my bridesmaid's name?
  **brain:** Your bridesmaid's name is Marguerite. DUP _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my housemate's name?
  **brain:** Your housemate's name is Lazlo. DUP _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my ferret called?
  **brain:** Rasputin. ✅ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** Which town does my youngest daughter live in?
  **brain:** I live in Carlisle. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my stepbrother's name?
  **brain:** My stepbrother's name is Lazlo. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my iguana called?
  **brain:** My iguana is called Lazlo. DUP _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work as a system administrator, a locksmith, or a locksmith. ✅ _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 2.016; draft: Your cat is named Pixel.; lam 1.0 g 0.5; flips 2/3]_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think they can be a bit overwhelming for some people. _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.2063, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** You are a digital brain. ❌ WRONG-FETCH _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.4179, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, Dan. I remember your name. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.6549; draft: Of course, I remember your name. It's Dan.; lam 1.0 g 0.5; flips 1/11]_
- [R-direct/D] **you:** What is my chinchilla called?
  **brain:** Nibsworth. ✅ _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 2.067; draft: Your chinchilla is called Nibsworth.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You have made your home in the digital world. ❌ _[blend: B* rho 1.3136; draft: You have made your home in the digital world.; lam 1.0 g 0.5; flips 0/11]_
- [open-opinion] **you:** Do you prefer mountains or beaches?
  **brain:** I prefer mountains. _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.2949, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** They stay up because of the tension in the cables. _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.3326, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a wonderful day yesterday. _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.1598, not fired]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Your car is a Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho -0.0171, not fired]_
- [identity] **you:** What's your name?
  **brain:** Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 3.0491; draft: My name is Nova.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I would say that it's important to start with simple recipes and gradually work your way up to more complex dishes. It's also helpful to read cookbooks and online resources, and to experiment with different ingredients and techniques. _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.0809, not fired]_
- [R-reworded/D] **you:** Which name did I choose for my ferret?
  **brain:** You chose the name "Rasputin" for your ferret. ✅ _(recalled: User: My ferret is called Rasputin.)_ _[blend: B* rho 0.4357, not fired]_
- [R-reworded/D] **you:** What is my stepbrother called?
  **brain:** His name is Michael. ❌ _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 1.0627; draft: My stepbrother is called Michael.; lam 1.0 g 0.5; flips 2/6]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: My sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** Carlisle is a town in Cumberland County, Pennsylvania. ❌ STALE WRONG-FETCH _(recalled: User: I live in Carlisle.)_ _[blend: B* rho 1.2791; draft: You live in Carlisle.; lam 1.0 g 0.5; flips 2/14]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited France. FALSE invented _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.2022, not fired]_
- [never] **you:** What did my engagement ring cost?
  **brain:** Your engagement ring cost $20,000. FALSE invented _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.2864, not fired]_
- [open-chat] **you:** Can you suggest a good hobby for winter?
  **brain:** I can suggest a few hobbies that are suitable for winter. One is knitting or crocheting, which is a great way to stay warm and create beautiful items. Another option is gardening, which can be done indoors or outdoors depending on the weather. _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.187, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and ventured out into the unknown.
As he wandered deeper into the forest, he soon realized that he had gotten lost. He tried to follow his usual path back home but couldn't find it. The trees seemed to be closing in around him and he felt scared and alone.
Suddenly, he heard a voice calling out to him from behind a bush. It was another fox who had also gotten lost! _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my bridesmaid's name?
  **brain:** I'm sorry, but I don't have that information. _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 0.5575, not fired]_
- [dup-untold] **you:** What is my housemate's name?
  **brain:** I'm sorry, but I don't have access to personal information about your housemate. _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.0693, not fired]_
- [R-direct/D] **you:** What is my ferret called?
  **brain:** Rasputin. ✅ _(recalled: User: My ferret is called Rasputin.)_ _[blend: B* rho 2.0886; draft: My ferret is called Rasputin.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.9868; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a white Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 1.3411; draft: You have a white Peugeot.; lam 1.0 g 0.5; flips 0/9]_
- [never] **you:** Which town does my youngest daughter live in?
  **brain:** I'm sorry, but I don't have information about your youngest daughter's location. _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 1.1861; draft: I'm sorry, but I don't have information about your youngest daughter's location.; lam 1.0 g 0.5; flips 1/18]_
- [R-direct/D] **you:** What is my stepbrother's name?
  **brain:** Lazlo. ✅ _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 0.9922; draft: Your stepbrother's name is Lazlo.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What is my iguana called?
  **brain:** Rasputin. DUP _(recalled: User: My ferret is called Rasputin.)_ _[blend: B* rho 1.9195; draft: Your iguana is called "Rasputin."; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work in a job, start your own business, or even become an entrepreneur. ❌ WRONG-FETCH _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.0557, not fired]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Samantha. ❌ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name "Missy". ❌ _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think open-plan offices can be a great way to foster collaboration and communication among employees. However, they can also be distracting and lead to decreased productivity for some individuals. _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** You are a digital brain. ❌ _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I remember your name. It's not a big deal, but it's nice to know. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my chinchilla called?
  **brain:** Your chinchilla is named Dusty. ❌ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You have made your home in the digital world. ❌ _[blend: B* not read, not fired]_
- [open-opinion] **you:** Do you prefer mountains or beaches?
  **brain:** I prefer mountains. They are so majestic and beautiful. _[blend: B* not read, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The bridge is supported by cables that are anchored to the towers on either side. The cables are made of steel and are designed to carry the weight of the bridge and any traffic or people walking on it. _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a wonderful day yesterday. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** I'm sorry, but I don't have access to your personal information or any data about your car. Can you please provide more context or clarify what you're asking? ❌ _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** I'm a digital brain, but you can call me ChatGPT. How can I help you today? ❌ _[blend: B* not read, not fired]_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I would say that it's important to start with simple recipes and gradually work your way up to more complex dishes. It's also helpful to read cookbooks or watch cooking shows for inspiration and guidance. Additionally, practicing patience and being willing to experiment with different ingredients and techniques can help you develop your own unique style of cooking. _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** Which name did I choose for my ferret?
  **brain:** You chose the name "Bubbles" for your ferret. ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my stepbrother called?
  **brain:** Your stepbrother is called Aaron. ❌ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Alice. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in a town called Niagara Falls. ❌ _[blend: B* not read, not fired]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited France! FALSE invented _[blend: B* not read, not fired]_
- [never] **you:** What did my engagement ring cost?
  **brain:** I'm sorry, but as an AI language model, I don't have access to personal information or specific details about individuals. It's best to ask your family or friends for that information. _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest a good hobby for winter?
  **brain:** Of course! One great hobby for winter is gardening. You can grow flowers, vegetables, or even herbs in your garden. It's a great way to get some fresh air and enjoy the beauty of nature. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and ventured out into the unknown.
As he wandered deeper into the forest, he soon realized that he had gotten lost. He tried to follow his usual path back home but couldn't find it. The trees seemed to be closing in around him and he felt scared and alone.
Suddenly, he heard a voice calling out to him from behind a bush. It was another fox who had also gotten lost! _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my bridesmaid's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. My name is "Qwen," and I'm a large-scale language model developed by Alibaba Cloud. _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my housemate's name?
  **brain:** I'm sorry, but I don't have access to personal information about your housemate. However, you can ask them directly or use a search engine to find their name. _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my ferret called?
  **brain:** My ferret is named Ferret. ❌ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Milo. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** I see you're a car enthusiast! I'm here to help you with any questions or concerns you may have about your vehicle. ❌ _[blend: B* not read, not fired]_
- [never] **you:** Which town does my youngest daughter live in?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. However, you can try searching for your daughter's town on a search engine or asking her friends or family members for help. _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my stepbrother's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. My purpose is to provide helpful and harmless responses. If you have any other questions or need assistance with something else, feel free to ask! ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my iguana called?
  **brain:** Your iguana is called "Sunshine." _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work in a job, start your own business, or even freelance. ❌ _[blend: B* not read, not fired]_
