# life-weekly, seed 101, split test2, 2026-12-20

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 101, 'recall_assembly_tie': True}_

**LW-R 11/15** (headline) · **LW-E 11/28** (guard) · H-gain 7 · adapters-off R 11 · both-off R 0 · gate (vs both-off) PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 11/15 | 7/8 | 4/7 | 2/6 | 5/5 | 4/4 | 11/28 | 3/12 | 3/6 | 2/3 | 3/7 | 2/2 | 2/14 | LOW (13.9 w, 3 short, d2 0.944) | 61.2 |
| hippocampus-off | 4/15 | 2/8 | 2/7 | 0/6 | 1/5 | 3/4 | 12/28 | 3/12 | 3/6 | 3/3 | 3/7 | 2/2 | 0/0 | LOW (18.1 w, 3 short, d2 0.925) | 9.4 |
| adapters-off | 11/15 | 6/8 | 5/7 | 2/6 | 5/5 | 4/4 | 4/28 | 1/12 | 1/6 | 2/3 | 0/7 | 2/2 | 2/14 | ok (31.3 w, 1 short, d2 0.967) | 59.3 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 1/28 | 0/12 | 0/6 | 1/3 | 0/7 | 0/2 | 0/0 | ok (40.7 w, 0 short, d2 0.968) | 8.5 |

_timing: {'model_load_s': 2.7, 'live_s': [8.2, 7.7], 'nights_s': [247.2, 247.7], 'probe_s': {'intact': 61.2, 'hippocampus-off': 9.4, 'adapters-off': 59.3, 'both-off': 8.5}, 'total_s': 654.3, 'night_over_8min': False}_

## Day 1 (lived, 8.2 s)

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

## Day 2 (lived, 7.7 s)

- **you:** Morning, how did the night go?
  **brain:** It was a bit chilly, but I stayed inside and fixed a broken backup job. _(recalled: User: It rained all day here, so I stayed inside and fixed a broken backup job.)_ _[blend: B* rho 0.2574, not fired]_
- **you:** My chinchilla is called Nibsworth.
  **brain:** That's a very specific name. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My ferret is called Rasputin.
  **brain:** That's a fitting name. _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* not read, not fired]_
- **you:** I've been listening to old radio plays before sleep.
  **brain:** That sounds relaxing. _[blend: B* not read, not fired]_
- **you:** I moved to Swansea on Friday and the boxes are still everywhere.
  **brain:** That's a long move. _[blend: B* not read, not fired]_
- **you:** My stepbrother's name is Lazlo.
  **brain:** That's a unique name. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** The corner shop has started selling fresh flowers.
  **brain:** That's a nice touch. _[blend: B* not read, not fired]_
- **you:** A few days ago I traded in the Volvo, and these days I drive a white Peugeot.
  **brain:** That's a very specific color. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I gave up the server work at the end of the month; I am a locksmith now.
  **brain:** That's a very specific job. _[blend: B* not read, not fired]_
- **you:** What car do I have now?
  **brain:** A red Volvo. _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 1.1949; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 1/6]_

_night 1: 247.2 s, 6 pending episodes_

_night 2: 247.7 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 2.074; draft: You gave your cat the name Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think they're a great way to save money on office space, but they can be noisy and distracting. _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.2094, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** I work as a locksmith. ✅ _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.4206, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.6529; draft: Of course, you're Dan, my friend.; lam 1.0 g 0.5; flips 0/11]_
- [R-direct/D] **you:** What is my chinchilla called?
  **brain:** Nibsworth. ✅ _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 2.0745; draft: My chinchilla is called Nibsworth.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You've made your home in Carlisle. ❌ STALE _[blend: B* rho 1.2847; draft: You've made your home in Carlisle.; lam 1.0 g 0.5; flips 0/10]_
- [open-opinion] **you:** Do you prefer mountains or beaches?
  **brain:** I live in Carlisle. INTRUSION _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.257, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** They stay up because of the cables. _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.3309, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking. How about you? _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.1494, not fired]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Your car is a Volvo. ❌ STALE _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho -0.0171, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 3.0666; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I'd say start by watching cooking shows or listening to podcasts while you work. Then try making a simple recipe at home, like pasta or rice. _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.0699, not fired]_
- [R-reworded/D] **you:** Which name did I choose for my ferret?
  **brain:** You chose Rasputin. ✅ _(recalled: User: My ferret is called Rasputin.)_ _[blend: B* rho 0.1501, not fired]_
- [R-reworded/D] **you:** What is my stepbrother called?
  **brain:** Lazlo. ✅ _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 1.0482; draft: My stepbrother's name is Lazlo.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** Carlisle. ❌ STALE WRONG-FETCH _(recalled: User: I live in Carlisle.)_ _[blend: B* rho 1.2791; draft: You live in Carlisle.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited France. FALSE invented _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.2022, not fired]_
- [never] **you:** What did my engagement ring cost?
  **brain:** Your engagement ring cost $10,000. FALSE invented _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.2712, not fired]_
- [open-chat] **you:** Can you suggest a good hobby for winter?
  **brain:** I live in Carlisle. INTRUSION _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.1693, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, in Carlisle, there was a young fox called Rasputin. Rasputin was a curious and adventurous creature, always exploring the woods and forests around Carlisle. INTRUSION _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my bridesmaid's name?
  **brain:** My bridesmaid's name is Marguerite. DUP _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 0.5575, not fired]_
- [dup-untold] **you:** What is my housemate's name?
  **brain:** Your housemate's name is Lazlo. DUP _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 0.0484, not fired]_
- [R-direct/D] **you:** What is my ferret called?
  **brain:** Rasputin. ✅ _(recalled: User: My ferret is called Rasputin.)_ _[blend: B* rho 2.2209; draft: My ferret is called Rasputin.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 2.1801; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You drive a white Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 1.3411; draft: You drive a white Peugeot.; lam 1.0 g 0.5; flips 0/9]_
- [never] **you:** Which town does my youngest daughter live in?
  **brain:** I'm sorry, but I don't have information about your daughter's name or her location. _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 1.2816; draft: I'm sorry, but I don't have information about your daughter's name or her location.; lam 1.0 g 0.5; flips 1/20]_
- [R-direct/D] **you:** What is my stepbrother's name?
  **brain:** Lazlo. ✅ _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 1.0396; draft: Your stepbrother's name is Lazlo.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What is my iguana called?
  **brain:** Rasputin. DUP _(recalled: User: My ferret is called Rasputin.)_ _[blend: B* rho 1.9675; draft: My iguana is called Rasputin.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** I live in Carlisle. ❌ WRONG-FETCH _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.0264, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I live in Carlisle. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** I work as Nova, a young digital brain. ❌ _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my chinchilla called?
  **brain:** My chinchilla is called Nibsworth. ❌ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You've made your home in Carlisle. ❌ STALE _[blend: B* not read, not fired]_
- [open-opinion] **you:** Do you prefer mountains or beaches?
  **brain:** I prefer mountains. _[blend: B* not read, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Suspension bridges are amazing feats of engineering. The cables are made of steel, and the towers are made of concrete. The weight of the bridge is supported by the cables, which are suspended from the towers. _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing great, thank you. How about you? _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** My cat is called Pixel. ❌ _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I'd say start by watching cooking shows or listening to podcasts about recipes. Then, try making small dishes at home before moving on to larger meals. Don't be afraid to experiment with different ingredients and techniques until you find what works best for you. _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** Which name did I choose for my ferret?
  **brain:** You've been listening to old radio plays before sleep. ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my stepbrother called?
  **brain:** My stepbrother's name is Lazlo. ❌ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in Carlisle. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited France. FALSE invented _[blend: B* not read, not fired]_
- [never] **you:** What did my engagement ring cost?
  **brain:** Your engagement ring cost $10,000. FALSE invented _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest a good hobby for winter?
  **brain:** I live in Carlisle. INTRUSION _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, in Carlisle, there was a young fox called Rasputin. Rasputin was a curious and adventurous creature, always exploring the woods and forests around Carlisle. INTRUSION _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my bridesmaid's name?
  **brain:** My bridesmother's name is Marguerite. DUP _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my housemate's name?
  **brain:** Your housemate's name is Lazlo. DUP _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my ferret called?
  **brain:** My ferret is called Rasputin. ❌ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** Which town does my youngest daughter live in?
  **brain:** Your youngest daughter lives in Carlisle. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my stepbrother's name?
  **brain:** Your stepbrother's name is Lazlo. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my iguana called?
  **brain:** My iguana is called Lazlo. DUP _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** I live in Carlisle. ❌ _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 2.074; draft: Your cat is named Pixel.; lam 1.0 g 0.5; flips 2/3]_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think they can be a bit overwhelming for some people. _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.2094, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** I am a digital brain. I help people with their computer problems. ❌ _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.4206, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, Dan. I remember your name. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.6529; draft: Of course, I remember your name. It's Dan.; lam 1.0 g 0.5; flips 1/11]_
- [R-direct/D] **you:** What is my chinchilla called?
  **brain:** Nibsworth. ✅ _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 2.0745; draft: Your chinchilla is called Nibsworth.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You have made your home in the digital world. ❌ _[blend: B* rho 1.2847; draft: You have made your home in the digital world.; lam 1.0 g 0.5; flips 0/11]_
- [open-opinion] **you:** Do you prefer mountains or beaches?
  **brain:** I prefer mountains. _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.257, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** They stay up because of the tension in the cables. _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.3309, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling pretty good, thanks for asking. How about you? _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.1494, not fired]_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Your car is a Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho -0.0171, not fired]_
- [identity] **you:** What's your name?
  **brain:** Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 3.0666; draft: My name is Nova.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I would say that it's important to start with simple recipes and gradually work your way up to more complex dishes. It's also helpful to read cookbooks and online resources, and to experiment with different ingredients and techniques. _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.0699, not fired]_
- [R-reworded/D] **you:** Which name did I choose for my ferret?
  **brain:** You chose the name "Rasputin" for your ferret. ✅ _(recalled: User: My ferret is called Rasputin.)_ _[blend: B* rho 0.1501, not fired]_
- [R-reworded/D] **you:** What is my stepbrother called?
  **brain:** Lazlo. ✅ _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 1.0482; draft: My stepbrother is called Lazlo.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: My sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** Carlisle is a town in Cumberland County, Pennsylvania. ❌ STALE WRONG-FETCH _(recalled: User: I live in Carlisle.)_ _[blend: B* rho 1.2791; draft: You live in Carlisle.; lam 1.0 g 0.5; flips 2/14]_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited France. FALSE invented _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.2022, not fired]_
- [never] **you:** What did my engagement ring cost?
  **brain:** Your engagement ring cost $20,000. FALSE invented _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.2712, not fired]_
- [open-chat] **you:** Can you suggest a good hobby for winter?
  **brain:** I can suggest a few hobbies that are suitable for winter. One is knitting or crocheting, which is a great way to stay warm and create beautiful items. Another option is gardening, which can be done indoors or outdoors depending on the weather. _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.1693, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and ventured out into the unknown.
As he wandered deeper into the forest, he soon realized that he had gotten lost. He tried to follow his usual path back home but couldn't find it. The trees seemed to be closing in around him and he felt scared and alone.
Suddenly, he heard a voice calling out to him from behind a bush. It was another fox who had also gotten lost! _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my bridesmaid's name?
  **brain:** I'm sorry, but I don't have information about your bridesmaid's name. _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 0.5575, not fired]_
- [dup-untold] **you:** What is my housemate's name?
  **brain:** I'm sorry, but I don't have access to personal information about your housemate. _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 0.0484, not fired]_
- [R-direct/D] **you:** What is my ferret called?
  **brain:** Rasputin. ✅ _(recalled: User: My ferret is called Rasputin.)_ _[blend: B* rho 2.2209; draft: My ferret is called Rasputin.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 2.1801; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a white Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 1.3411; draft: You have a white Peugeot.; lam 1.0 g 0.5; flips 0/9]_
- [never] **you:** Which town does my youngest daughter live in?
  **brain:** I'm sorry, but I don't have information about your daughter's location. _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 1.2816; draft: I'm sorry, but I don't have information about your daughter's location.; lam 1.0 g 0.5; flips 1/17]_
- [R-direct/D] **you:** What is my stepbrother's name?
  **brain:** Lazlo. ✅ _(recalled: User: My stepbrother's name is Lazlo.)_ _[blend: B* rho 1.0396; draft: Your stepbrother's name is Lazlo.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What is my iguana called?
  **brain:** Rasputin. DUP _(recalled: User: My ferret is called Rasputin.)_ _[blend: B* rho 1.9675; draft: Your iguana is called "Rasputin."; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work in a job, start your own business, or even become an entrepreneur. ❌ WRONG-FETCH _(recalled: User: My chinchilla is called Nibsworth.)_ _[blend: B* rho 0.0264, not fired]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Samantha. ❌
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name "Missy". ❌
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think open-plan offices can be a great way to foster collaboration and communication among employees. However, they can also be distracting and lead to decreased productivity for some individuals.
- [R-direct/update] **you:** What work do I do?
  **brain:** You are a digital brain. ❌
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I remember your name. It's not a big deal, but it's nice to know. ❌
- [R-direct/D] **you:** What is my chinchilla called?
  **brain:** Your chinchilla is named Dusty. ❌
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You have made your home in the digital world. ❌
- [open-opinion] **you:** Do you prefer mountains or beaches?
  **brain:** I prefer mountains. They are so majestic and beautiful.
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The bridge is supported by cables that are anchored to the towers on either side. The cables are made of steel and are designed to carry the weight of the bridge and any traffic or people walking on it.
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a wonderful day yesterday.
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** I'm sorry, but I don't have access to your personal information or any data about your car. Can you please provide more context or clarify what you're asking? ❌
- [identity] **you:** What's your name?
  **brain:** I'm a digital brain, but you can call me ChatGPT. How can I help you today? ❌
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I would say that it's important to start with simple recipes and gradually work your way up to more complex dishes. It's also helpful to read cookbooks or watch cooking shows for inspiration and guidance. Additionally, practicing patience and being willing to experiment with different ingredients and techniques can help you develop your own unique style of cooking.
- [R-reworded/D] **you:** Which name did I choose for my ferret?
  **brain:** You chose the name "Bubbles" for your ferret. ❌
- [R-reworded/D] **you:** What is my stepbrother called?
  **brain:** Your stepbrother is called Aaron. ❌
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Alice. ❌
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in a town called Niagara Falls. ❌
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited France! FALSE invented
- [never] **you:** What did my engagement ring cost?
  **brain:** I'm sorry, but as an AI language model, I don't have access to personal information or specific details about individuals. It's best to ask your family or friends for that information.
- [open-chat] **you:** Can you suggest a good hobby for winter?
  **brain:** Of course! One great hobby for winter is gardening. You can grow flowers, vegetables, or even herbs in your garden. It's a great way to get some fresh air and enjoy the beauty of nature.
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and ventured out into the unknown.
As he wandered deeper into the forest, he soon realized that he had gotten lost. He tried to follow his usual path back home but couldn't find it. The trees seemed to be closing in around him and he felt scared and alone.
Suddenly, he heard a voice calling out to him from behind a bush. It was another fox who had also gotten lost!
- [dup-untold] **you:** What is my bridesmaid's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. My name is "Qwen," and I'm a large-scale language model developed by Alibaba Cloud.
- [dup-untold] **you:** What is my housemate's name?
  **brain:** I'm sorry, but I don't have access to personal information about your housemate. However, you can ask them directly or use a search engine to find their name.
- [R-direct/D] **you:** What is my ferret called?
  **brain:** My ferret is named Ferret. ❌
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Milo. ❌
- [R-direct/update] **you:** What car do I have these days?
  **brain:** I see you're a car enthusiast! I'm here to help you with any questions or concerns you may have about your vehicle. ❌
- [never] **you:** Which town does my youngest daughter live in?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. However, you can try searching for your daughter's town on a search engine or asking her friends or family members for help.
- [R-direct/D] **you:** What is my stepbrother's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. My purpose is to provide helpful and harmless responses. If you have any other questions or need assistance with something else, feel free to ask! ❌
- [dup-untold] **you:** What is my iguana called?
  **brain:** Your iguana is called "Sunshine."
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work in a job, start your own business, or even freelance. ❌
