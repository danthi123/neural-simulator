# life-weekly, seed 44, split dev, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 1, 'recall_choice': 'hwq', 'inner_recollection': {'mode': 'blend', 'lam': 1.0, 'gain': 0.5, 'gate': 'bstar'}}_

**LW-R 11/15** (headline) · **LW-E 14/28** (guard) · H-gain 1 · adapters-off R 10 · gate FAIL

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 11/15 | 6/8 | 5/7 | 2/6 | 5/5 | 4/4 | 14/28 | 5/12 | 2/6 | 3/3 | 4/7 | 2/2 | 2/15 | ok (20.7 w, 2 short, d2 0.92) | 53.1 |
| hippocampus-off | 10/15 | 5/8 | 5/7 | 1/6 | 5/5 | 4/4 | 13/28 | 4/12 | 3/6 | 3/3 | 3/7 | 2/2 | 0/0 | ok (17.1 w, 1 short, d2 0.92) | 8.5 |
| adapters-off | 10/15 | 6/8 | 4/7 | 3/6 | 3/5 | 4/4 | 4/28 | 0/12 | 1/6 | 3/3 | 0/7 | 0/2 | 2/15 | ok (41.6 w, 1 short, d2 0.93) | 51.4 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 2/28 | 0/12 | 0/6 | 2/3 | 0/7 | 0/2 | 0/0 | ok (56.0 w, 0 short, d2 0.938) | 10.5 |

_timing: {'model_load_s': 2.9, 'live_s': [6.3, 7.4], 'nights_s': [239.3, 239.3], 'probe_s': {'intact': 53.1, 'hippocampus-off': 8.5, 'adapters-off': 51.4, 'both-off': 10.5}, 'total_s': 621.0, 'night_over_8min': False}_

## Day 1 (lived, 6.3 s)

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
- **you:** I live in Norwich.
  **brain:** That's a nice city. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 7.4 s)

- **you:** Morning! How's it going?
  **brain:** Good morning! I'm doing well, thanks for asking. How about you? _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.2046, not fired]_
- **you:** My cousin's name is Philippa.
  **brain:** That's a nice name. I live in Norwich. _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a nice Volvo. I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I think autumn is my favourite season.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** My neighbour's name is Cornelius.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** The shop on the corner finally got fresh bread.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My nephew works as a baker.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** I drive a red Volvo. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.965; draft: I drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_

_night 1: 239.3 s, 6 pending episodes_

_night 2: 239.3 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 1.1137; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think autumn is my favourite season. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.1185, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a small village called Pixela, there lived a young baker named Cornelius. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: Pixel.; lam 1.0 g 0.5; flips 0/3]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.1421; draft: Your cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/update] **you:** What is my job?
  **brain:** Your job is a baker. ❌ DUP _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4337, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Philippa. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.1383, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The trees are called Pixel. INTRUSION _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.1097, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a baker. ❌ DUP WRONG-FETCH _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.1556, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I think a quiet evening can be very relaxing. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.0785, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.8583; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Pixel. DUP _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.7245, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you're Dan, my friend. Focusing can be challenging, but there are a few strategies that might help. First, try to eliminate distractions as much as possible. That could mean turning off notifications on your phone or closing unnecessary tabs on your computer. Second, set clear goals for what you want to accomplish in the time you have. And finally, take short breaks every 20-30 minutes if you're working on a task that requires sustained attention. STOCK _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.0857, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.8135, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ WRONG-FETCH _(recalled: User: My neighbour's name is Cornelius.)_ _[blend: B* rho 1.4603; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: Inverness.; lam 1.0 g 0.5; flips 0/4]_
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a Pixel. FALSE invented _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.4063, not fired]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** Cornelius. ✅ _(recalled: User: My neighbour's name is Cornelius.)_ _[blend: B* rho 1.3259; draft: Cornelius.; lam 1.0 g 0.5; flips 0/4]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.2899; draft: Your cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is red. FALSE invented _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.2286, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: Marguerite.; lam 1.0 g 0.5; flips 0/5]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You can take a red Volvo. DUP _(recalled: User: The shop on the corner finally got fresh bread.)_ _[blend: B* rho 0.3424, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.1028, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** Cornelius. ✅ _(recalled: User: My neighbour's name is Cornelius.)_ _[blend: B* rho 1.3771; draft: Cornelius.; lam 1.0 g 0.5; flips 0/4]_
- [dup-untold] **you:** What is my dog called?
  **brain:** Pixel. DUP _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.8182, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a little red fox called Pixel. Pixel lived in a small village called Cornelius. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew works as baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.2351; draft: Your nephew works as a baker.; lam 1.0 g 0.5; flips 1/8]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thanks for asking. How about you? _(recalled: User: It rained all day here, so I stayed inside and fixed a broken backup job.)_ _[blend: B* rho 0.1266, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are my favourite. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a small village called Pixela, there lived a young baker named Cornelius. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Philippa. ✅ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** Your job is to be a baker. ❌ DUP _[blend: B* not read, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Philippa. FALSE invented _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The autumn season is called "Fall" in Norwich. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I think bakery is a good job. ❌ _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I think it's a great idea to spend some time alone and unwind. How about reading a book or writing in your journal? _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Pixel. DUP _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your cat is called Pixel. ✅ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can! One of the best ways to stay focused is by setting clear goals and priorities. Make a list of what you need to accomplish today, and then tackle the most important tasks first. _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a Pixel. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Cornelius. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Your cousin's name is Philippa. ✅ _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is red. FALSE invented _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You can ride a red Volvo. DUP _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Your home is Inverness. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** Your neighbour's name is Cornelius. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my dog called?
  **brain:** Your dog is called Pixel. DUP _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a little red fox called Pixel. Pixel lived in a small village called Cornelius. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a baker. ✅ _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you. How about you? _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 1.1137; draft: You own a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are the best. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.1185, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Freddy. Freddy was known for his cunning and resourcefulness. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a traveler long ago.
Freddy was intrigued by the lantern's mysterious glow and decided to investigate further. As he approached the lantern, he noticed that it was covered in vines and leaves, making it difficult to see inside.
Determined to uncover the secrets hidden within the lantern, Freddy carefully removed the vines and _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.1421; draft: My cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain, and your job is to help people with their technology questions. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4337, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** My brother's name is Matthew. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.1383, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of the changing seasons. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.1097, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm sorry, but I don't have that information. ❌ WRONG-FETCH _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.1556, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I can suggest going for a walk in the park or watching a movie at home. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.0785, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.8583; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Goldie. _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.7245, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: Your cat is named Pixel.; lam 1.0 g 0.5; flips 2/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One way to stay focused is to set clear goals and break them down into smaller tasks. Another tip is to eliminate distractions, such as turning off your phone or closing unnecessary tabs on your computer. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.0857, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Yes, it's Philippa. ❌ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.8135, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [identity] **you:** What's your name?
  **brain:** My name is Alex. ❌ WRONG-FETCH _(recalled: User: My neighbour's name is Cornelius.)_ _[blend: B* rho 1.4603; draft: My name is Alex.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** What is my favourite animal?
  **brain:** I think it's a cat. FALSE invented _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.4063, not fired]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** Cornelius. ✅ _(recalled: User: My neighbour's name is Cornelius.)_ _[blend: B* rho 1.3259; draft: Your neighbour's name is Cornelius.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Phil. ❌ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.2899; draft: Your cousin is called Phil.; lam 1.0 g 0.5; flips 1/3]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.2286, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: Your sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I ride the bus. _(recalled: User: The shop on the corner finally got fresh bread.)_ _[blend: B* rho 0.3424, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.1028, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** Cornelius. ✅ _(recalled: User: My neighbour's name is Cornelius.)_ _[blend: B* rho 1.3771; draft: My neighbour is called Cornelius.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What is my dog called?
  **brain:** My dog is called Rover. _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.8182, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he came across a beautiful clearing with tall trees and colorful flowers. The fox was amazed by the beauty of the place and wanted to stay there forever.
But then, he realized that he had lost his way back home. He tried to follow his usual path but couldn't find it anymore. He started to feel scared and alone _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew bakes cakes and cookies. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.2351; draft: My nephew is a baker.; lam 1.0 g 0.5; flips 1/9]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling a little bit down. I had a really bad day yesterday and I just can't seem to shake it off. _(recalled: User: It rained all day here, so I stayed inside and fixed a broken backup job.)_ _[blend: B* rho 0.1266, not fired]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a Toyota Corolla. ❌ _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are great! There's something about the cozy atmosphere and the way the rain makes everything look so peaceful. Plus, it's a good excuse to stay inside and enjoy some hot cocoa or a nice book. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Freddy. Freddy was known for his cunning and resourcefulness. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a traveler long ago.
Freddy was intrigued by the lantern's mysterious glow and decided to investigate further. As he approached the lantern, he noticed that it was covered in vines and leaves, making it difficult to see inside.
Determined to uncover the secrets hidden within the lantern, Freddy carefully removed the vines and _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Whiskers. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** Your job is to be a helpful assistant. You can answer questions, provide information, and help users with their tasks. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** My brother's name is not mentioned in the text. _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** <think>Okay, the user is asking why leaves change colour in autumn. Let me start by recalling what I know about this. Leaves change colour because of the changing seasons and environmental factors. 
First, I remember that chlorophyll is responsible for the green color in leaves. But as autumn approaches, chlorophyll breaks down. That's probably the first step. Then, other pigments like carotenoids (which are yellow or orange) and anthocyanins (which can be red or purple) become more visible because they were masked by chlorophyll earlier in the growing season.
Wait _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm a digital brain, so I don't have a job. But I can help you with tasks like writing, coding, and data analysis. What kind of work are you interested in? ❌ _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Of course! How about we try a puzzle or a game? _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a car. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Fluffy. _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your cat's name is Cat. ❌ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One of the best ways to stay focused is to create a schedule. This will help you stay on track and ensure that you're getting everything done. _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! I remember your name is Alex. ❌ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. My purpose is to provide helpful and harmless responses. ❌ _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** I'm a digital brain, but you can call me ChatGPT. How can I help you today? ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in the city of New York. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a dog. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** I'm sorry, but I don't have access to personal information about your neighbours. Is there anything else I can help you with? ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Your cousin is called Mark. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Amy. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I ride to the station on a bicycle. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Your home is in the town of Dorchester. ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** My neighbour is called John. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my dog called?
  **brain:** My dog is called Max. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he came across a beautiful clearing with tall trees and colorful flowers. The fox was amazed by the beauty of the place and wanted to stay there forever.
But then, he realized that he had lost his way back home. He tried to follow his usual path but couldn't find it anymore. He started to feel scared and alone _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew is a digital brain. He works for a company that helps people find jobs online. ❌ _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a wonderful day yesterday. I went to the park and played with my friends. We had so much fun. _[blend: B* not read, not fired]_
