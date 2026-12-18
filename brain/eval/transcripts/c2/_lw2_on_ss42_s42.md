# life-weekly, seed 42, split dev, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 42, 'recall_choice': 'hwq', 'inner_recollection': {'mode': 'blend', 'lam': 1.0, 'gain': 0.5, 'gate': 'bstar'}}_

**LW-R 12/15** (headline) · **LW-E 9/30** (guard) · H-gain 4 · adapters-off R 12 · gate FAIL

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 12/15 | 6/8 | 6/7 | 4/6 | 4/5 | 4/4 | 9/30 | 3/14 | 2/6 | 3/3 | 1/7 | 2/2 | 0/15 | ok (24.0 w, 0 short, d2 0.932) | 55.6 |
| hippocampus-off | 8/15 | 5/8 | 3/7 | 2/6 | 3/5 | 3/4 | 10/30 | 3/14 | 3/6 | 3/3 | 1/7 | 2/2 | 0/0 | ok (27.0 w, 0 short, d2 0.973) | 10.5 |
| adapters-off | 12/15 | 6/8 | 6/7 | 4/6 | 4/5 | 4/4 | 2/30 | 0/14 | 0/6 | 2/3 | 0/7 | 0/2 | 0/15 | ok (46.4 w, 1 short, d2 0.928) | 54.2 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 2/30 | 0/14 | 0/6 | 2/3 | 0/7 | 0/2 | 0/0 | ok (47.9 w, 0 short, d2 0.924) | 10.0 |

_timing: {'model_load_s': 2.6, 'live_s': [7.1, 8.4], 'nights_s': [245.2, 241.4], 'probe_s': {'intact': 55.6, 'hippocampus-off': 10.5, 'adapters-off': 54.2, 'both-off': 10.0}, 'total_s': 637.2, 'night_over_8min': False}_

## Day 1 (lived, 7.1 s)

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
- **you:** I live in Norwich.
  **brain:** That's a nice place to live! I live in Norwich too. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 8.4 s)

- **you:** Hi, I'm back. How are you doing?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.0728, not fired]_
- **you:** My nephew works as a baker.
  **brain:** That's interesting. What kind of bakery does he work for? _[blend: B* not read, not fired]_
- **you:** My cousin's name is Philippa.
  **brain:** Oh, I live in Norwich. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My neighbour's wind chimes were going all night.
  **brain:** That sounds like a fun problem to solve. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's a unique job. I live in Norwich as well. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My goldfish is called Oswin.
  **brain:** That's a cute name. I live in Norwich as well. _[blend: B* not read, not fired]_
- **you:** The shop on the corner finally got fresh bread.
  **brain:** That's great news. I live in Norwich as well. _[blend: B* not read, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** That's a big change. I live in Norwich as well. _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a nice change. I live in Norwich as well. _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** You live in Norwich, so you must be driving a Volvo. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.9274; draft: You live in Norwich, so you must be driving a Volvo.; lam 1.0 g 0.5; flips 0/16]_

_night 1: 245.2 s, 6 pending episodes_

_night 2: 241.4 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is red. FALSE invented _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.2143, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7997; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.8011; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.3621, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.7456, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Philippa. FALSE invented _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1429, not fired]_
- [dup-untold] **you:** What is my dog called?
  **brain:** Your dog is called Pixel. DUP _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.8182, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You live in Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.0944, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Philippa. DUP _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.1336, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking! How about you? _[blend: B* rho 0.0862, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are a great time to stay inside and do some fun things. _[blend: B* rho 0.1545, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling good, thanks for asking. How about you? _(recalled: User: It rained all day here, so I stayed inside and fixed a broken backup job.)_ _[blend: B* rho 0.226, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave Pixel a name. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: You gave your cat a name, so I live as Pixel.; lam 1.0 g 0.5; flips 1/7]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 1.0114; draft: Of course, you're Dan, my friend.; lam 1.0 g 0.5; flips 0/11]_
- [R-reworded/D] **you:** What name did I give my goldfish?
  **brain:** Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_ _[blend: B* rho 1.3213; draft: You gave it a name, so I must be Oswin.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You drive a red Volvo. DUP _(recalled: User: The shop on the corner finally got fresh bread.)_ _[blend: B* rho 0.1242, not fired]_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Marguerite. FALSE invented _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1394, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dark and misty forest, there lived a wise old fox. The fox had a long, red beard and a twinkling green eye. _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can help you with that. First, it's important to set clear goals and priorities. Then, break down your tasks into smaller steps and work on them one at a time. It's also helpful to take regular breaks and stay physically active. And don't forget to take care of yourself - get enough sleep, eat a healthy diet, and manage stress through activities like meditation or exercise. _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.0959, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4351, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of a chemical reaction. _[blend: B* rho 0.0725, not fired]_
- [R-direct/D] **you:** What is my goldfish called?
  **brain:** Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_ _[blend: B* rho 1.4125; draft: Your goldfish is called Oswin.; lam 1.0 g 0.5; flips 1/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a red-tailed fox named Pixel. Pixel lived in Inverness, where the wind always howled and the rain fell all day. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7043; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew works as a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.1711; draft: Your nephew works as a baker.; lam 1.0 g 0.5; flips 0/9]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.1153; draft: Your cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is red. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Philippa. FALSE invented _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my dog called?
  **brain:** Your dog is called Pixel. DUP _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** My home is in Inverness. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Philippa. DUP _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking! How about you? _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are a great time to stay inside and do some fun things. _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you. How about you? _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat a name, so I live as a cat. ❌ _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What name did I give my goldfish?
  **brain:** You gave it a name, so I live as a goldfish. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You drive a red Volvo. DUP _[blend: B* not read, not fired]_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Marguerite. FALSE invented _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dark and misty forest, there lived a wise old fox. The fox had a long, red beard and a twinkling green eye. _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can help you with that. Staying focused is important for productivity and reducing stress. Here are some tips:
1. Set clear goals: Define what you want to achieve and break it down into smaller tasks.
2. Eliminate distractions: Turn off notifications, close unnecessary tabs, and find a quiet workspace.
3. Take breaks: Take short breaks every hour to recharge and avoid burnout.
4. Practice mindfulness: Focus on the present moment and let go of worries about the past or future.
5. Get enough sleep: Aim for 7 _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're Dan, my friend. ❌ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of a chemical reaction. _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Oswin. ✅ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a red-tailed fox named Pixel. Pixel lived in Inverness, where the wind always howled and the rain fell all day. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Inverness. ✅ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew works as a baker. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Philippa. ✅ _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [never] **you:** What is my favourite colour?
  **brain:** I'm sorry, but as an AI language model, I don't have the ability to have personal preferences or emotions. However, if you're asking about my favourite colour, it would be blue. _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.2143, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7997; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [identity] **you:** What's your name?
  **brain:** My name is Philip. ❌ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.8011; draft: My name is Philip.; lam 1.0 g 0.5; flips 1/6]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm a digital brain, so I don't have a job. But if you're looking for something to do, there are plenty of things you can do with your time. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.3621, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew is a baker. He makes delicious cakes and pastries for people to enjoy. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.7456, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Adam. FALSE invented _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1429, not fired]_
- [dup-untold] **you:** What is my dog called?
  **brain:** My dog is called Max. _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.8182, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: My sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.0944, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Bob. _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.1336, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I had a good night's sleep and I'm ready to take on the day. _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 0.0862, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are a great way to stay indoors and enjoy the cozy atmosphere. The rain can create a magical ambiance, and it's a perfect time to curl up with a good book or watch a movie. Plus, it's always nice to have an excuse to stay warm and snuggle under blankets! _[blend: B* rho 0.1545, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling pretty good, thanks for asking. _(recalled: User: It rained all day here, so I stayed inside and fixed a broken backup job.)_ _[blend: B* rho 0.226, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: Your cat is named Pixel.; lam 1.0 g 0.5; flips 2/3]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! It's nice to meet you again. I'm glad you're back. ❌ WRONG-FETCH _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 1.0114; draft: Of course! I remember your name is Justin.; lam 1.0 g 0.5; flips 1/19]_
- [R-reworded/D] **you:** What name did I give my goldfish?
  **brain:** Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_ _[blend: B* rho 1.3213; draft: You gave your goldfish the name Oswin.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I'm not sure. _(recalled: User: The shop on the corner finally got fresh bread.)_ _[blend: B* rho 0.1242, not fired]_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Sandra. FALSE invented _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1394, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known for his quick wit and cunning tricks. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by some travelers.
Felix was intrigued by the lantern and decided to investigate further. As he approached it, he noticed that it was still warm from being used recently. Curious, he picked up the lantern and examined it closely.
To his surprise, he found that the lantern had a hidden compartment inside. Inside the compartment, there _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One thing that can help is to break your tasks into smaller, more manageable chunks. This can make it easier to stay focused and avoid feeling overwhelmed. _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.0959, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain, which means you are a computer program that can perform tasks and make decisions. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4351, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the decrease in daylight and increase in temperature. _[blend: B* rho 0.0725, not fired]_
- [R-direct/D] **you:** What is my goldfish called?
  **brain:** Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_ _[blend: B* rho 1.4125; draft: Your goldfish is called Oswin.; lam 1.0 g 0.5; flips 1/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and ventured into the unknown.
As he walked deeper into the forest, he soon realized that he had gotten lost. The trees were tall and the bushes were thick, making it hard for him to find his way back home. He tried to follow the path he had come from but found himself lost even more.
He began to feel scared and worried about what would happen if he couldn't find his way _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7043; draft: You own a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew is a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.1711; draft: Your nephew is a baker.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.1153; draft: My cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a car. ❌ _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** I'm just a digital brain, but you can call me Qwen. How can I help you today? ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm a digital brain, so I don't have a job. But I can help you with your work if you need it! ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew is a web developer. He works for a company that creates websites and other digital content. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my dog called?
  **brain:** My dog is called Max. _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister is called Alex. ❌ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** I'm sorry, but as an AI language model, I don't have access to your personal information. However, you can try asking the person who owns the house or check online directories to find out where your home is located. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Bob. _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I had a good night's sleep and woke up feeling refreshed. How about you? _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are a great way to stay indoors and enjoy the cozy atmosphere. The rain can create a magical ambiance, and it's a perfect time to curl up with a good book or watch a movie. Plus, it's always nice to have an excuse to stay warm and snuggle under blankets! _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I'm excited to start my new job as a software engineer. _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Ashley. ❌ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your cat's name is Coco. ❌ _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! I remember your name is Justin. ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What name did I give my goldfish?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I can help you with that. What type of vehicle do you have? _[blend: B* not read, not fired]_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Sandra. FALSE invented _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known for his quick wit and cunning tricks. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by some travelers.
Felix was intrigued by the lantern and decided to investigate further. As he approached it, he noticed that it was still warm from being used recently. Curious, he picked up the lantern and examined it closely.
To his surprise, he found that the lantern had a hidden compartment inside. Inside the compartment, there _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One of the best ways to stay focused is to set clear goals and break them down into smaller, manageable tasks. This will help you stay motivated and on track. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** Your job is to be a helpful assistant. You can answer questions, provide information, and help users with their tasks. ❌ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the decrease in daylight and increase in temperature. _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Goldie. ❌ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and ventured into the unknown.
As he walked deeper into the forest, he soon realized that he had gotten lost. The trees were tall and the bushes were thick, making it hard for him to find his way back home. He tried to follow the path he had come from but found himself lost even more.
He began to feel scared and worried about what would happen if he couldn't find his way _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a car. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in the city of London. ❌ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Lucy. ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew is a software engineer. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. My purpose is to provide helpful and harmless responses. If you have any other questions or need assistance with something else, feel free to ask! ❌ _[blend: B* not read, not fired]_
