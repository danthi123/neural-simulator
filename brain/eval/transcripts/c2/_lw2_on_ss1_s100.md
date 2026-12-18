# life-weekly, seed 100, split dev, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 1, 'recall_choice': 'hwq', 'inner_recollection': {'mode': 'blend', 'lam': 1.0, 'gain': 0.5, 'gate': 'bstar'}}_

**LW-R 8/15** (headline) · **LW-E 8/30** (guard) · H-gain -1 · adapters-off R 9 · gate FAIL

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 8/15 | 4/8 | 4/7 | 2/6 | 2/5 | 4/4 | 8/30 | 3/14 | 2/6 | 3/3 | 0/7 | 2/2 | 2/15 | ok (10.9 w, 2 short, d2 0.884) | 55.0 |
| hippocampus-off | 9/15 | 5/8 | 4/7 | 0/6 | 5/5 | 4/4 | 10/30 | 4/14 | 3/6 | 3/3 | 0/7 | 2/2 | 0/0 | ok (14.9 w, 0 short, d2 0.887) | 8.5 |
| adapters-off | 9/15 | 5/8 | 4/7 | 4/6 | 2/5 | 3/4 | 2/30 | 0/14 | 0/6 | 2/3 | 0/7 | 0/2 | 2/15 | ok (40.1 w, 0 short, d2 0.909) | 54.5 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 2/30 | 0/14 | 0/6 | 2/3 | 0/7 | 0/2 | 0/0 | ok (46.9 w, 1 short, d2 0.903) | 10.7 |

_timing: {'model_load_s': 2.8, 'live_s': [7.0, 8.9], 'nights_s': [241.3, 238.1], 'probe_s': {'intact': 55.0, 'hippocampus-off': 8.5, 'adapters-off': 54.5, 'both-off': 10.7}, 'total_s': 628.9, 'night_over_8min': False}_

## Day 1 (lived, 7.0 s)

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
- **you:** I live in Norwich.
  **brain:** That's a nice place to live. What kind of jobs do you work? _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 8.9 s)

- **you:** Hi, I'm back. How are you doing?
  **brain:** I'm doing well, thanks for asking. How about you? _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.0728, not fired]_
- **you:** My nephew works as a baker.
  **brain:** That's interesting. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** My neighbour's name is Cornelius.
  **brain:** That's a unique name. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** I made a big pot of soup yesterday.
  **brain:** That sounds delicious. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** That's a nice change of pace. I work as a system administrator, mostly Linux servers. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a good change. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** My neighbour's wind chimes were going all night.
  **brain:** That sounds like a peaceful evening. I work as a system administrator, mostly Linux servers. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My dog is called Bramble.
  **brain:** That's a cute name. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's a unique career choice. I work as a system administrator, mostly Linux servers. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** You drive a green Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.965; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_

_night 1: 241.3 s, 6 pending episodes_

_night 2: 238.1 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: You gave your cat the name Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You made a big pot of soup. FALSE invented _(recalled: User: I made a big pot of soup yesterday.)_ _[blend: B* rho 1.2731; draft: You made a big pot of soup.; lam 1.0 g 0.5; flips 0/9]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ WRONG-FETCH _(recalled: User: My neighbour's name is Cornelius.)_ _[blend: B* rho 1.3569; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** He bakes. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.2351; draft: He works as a baker.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What is my favourite animal?
  **brain:** My sister's name is Marguerite. FALSE invented _[blend: B* rho 0.4063, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the temperature and the amount of sunlight. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.0742, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** Your job is a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4325, not fired]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Marguerite. DUP _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.8922; draft: Your cousin's name is Marguerite.; lam 1.0 g 0.5; flips 0/10]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, how about going for a walk or reading a book? _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.248, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.1137; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness now. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: You live in Inverness now.; lam 1.0 g 0.5; flips 2/5]_
- [never] **you:** What is my favourite colour?
  **brain:** My sister's name is Marguerite. FALSE invented _[blend: B* rho 0.2843, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.351; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2184; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Bramble. DUP _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** Your neighbour's wind chimes were going all night. ❌ WRONG-FETCH _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 1.3771; draft: Your neighbour's wind chimes were going all night.; lam 1.0 g 0.5; flips 0/12]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** Your neighbour's wind chimes were going all night. ❌ WRONG-FETCH _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 1.3259; draft: Your neighbour's wind chimes were going all night.; lam 1.0 g 0.5; flips 0/12]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I can help you with that. _(recalled: User: I made a big pot of soup yesterday.)_ _[blend: B* rho 0.1338, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** My neighbour's wind chimes were going all night. ❌ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.0968, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling good, thanks for asking. _(recalled: User: I made a big pot of soup yesterday.)_ _[blend: B* rho 0.2028, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.0785; draft: You gave your dog the name Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a land far away, there was a young fox. _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a baker. ❌ DUP _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.3239, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.8135, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You can ride a bus or a train. _[blend: B* rho 0.1338, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a little bit better. I made a big pot of soup yesterday. _(recalled: User: I made a big pot of soup yesterday.)_ _[blend: B* rho 0.1631, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _[blend: B* not read, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a big pot of soup. FALSE invented _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a baker. ✅ _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite animal?
  **brain:** My sister's name is Marguerite. FALSE invented _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of a process called photosynthesis. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** Your job is to be a baker. ❌ DUP _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Marguerite. DUP _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, how about trying a new recipe or cooking a big pot of soup? _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** My sister's name is Marguerite. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Your dog is called Bramble. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Bramble. DUP _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** Your neighbour's name is Cornelius. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Cornelius. ✅ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can help you with that. One of the best ways to stay focused is to set clear goals for yourself. When you know what you're working towards, it's easier to stay motivated and on track. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** My neighbour's wind chimes were going all night. ❌ _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you. How about you? _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** You gave your dog the name Bramble. ✅ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a land far away, there was a young fox. _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a baker. ❌ DUP _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You can ride a bus or a train. _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. How about you? _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: I'm sorry, but I don't have access to personal information about individuals.; lam 1.0 g 0.5; flips 1/17]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had soup. FALSE invented _(recalled: User: I made a big pot of soup yesterday.)_ _[blend: B* rho 1.2731; draft: You had a big pot of soup.; lam 1.0 g 0.5; flips 1/5]_
- [identity] **you:** What's your name?
  **brain:** My name is John. ❌ WRONG-FETCH _(recalled: User: My neighbour's name is Cornelius.)_ _[blend: B* rho 1.3569; draft: My name is John.; lam 1.0 g 0.5; flips 1/6]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew bakes. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.2351; draft: My nephew is a baker.; lam 1.0 g 0.5; flips 1/6]_
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is the tiger. FALSE invented _[blend: B* rho 0.4063, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the decrease in daylight and the increase in temperature. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.0742, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain, which means you are a computer program that can think and learn like a human. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4325, not fired]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Jack. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.8922; draft: Your cousin's name is Jack.; lam 1.0 g 0.5; flips 0/3]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** How about going for a walk in the park? _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.248, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.1137; draft: You own a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** What is my favourite colour?
  **brain:** I'm sorry, but as an AI language model, I don't have personal preferences or emotions. However, I can provide you with some information about the color red. Red is a warm and vibrant color that is often associated with passion, energy, and excitement. It is also a symbol of love and romance in many cultures. _[blend: B* rho 0.2843, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: Your sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.351; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2184; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Bubbles. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** My neighbour is called Bill. ❌ WRONG-FETCH _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 1.3771; draft: My neighbour is called Bill.; lam 1.0 g 0.5; flips 1/7]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** I'm sorry, but I don't have that information. ❌ WRONG-FETCH _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 1.3259; draft: I'm sorry, but I don't have that information.; lam 1.0 g 0.5; flips 0/13]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One thing that can help is to set clear goals for yourself. When you know what you want to achieve, it's easier to stay motivated and focused on the task at hand. _(recalled: User: I made a big pot of soup yesterday.)_ _[blend: B* rho 0.1338, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You live in Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.0968, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a wonderful day yesterday. _(recalled: User: I made a big pot of soup yesterday.)_ _[blend: B* rho 0.2028, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.0785; draft: Your dog's name is Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he soon realized that he had gotten lost. He looked around and saw that he was surrounded by tall trees and bushes. He felt scared and confused, but he knew that he had to find his way back home.
He started walking in different directions, hoping to find a path or some landmarks to help him navigate his way back _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known for his quick wit and cunning ways. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a lost traveler.
Felix was intrigued by the lantern's mysterious glow and decided to investigate further. As he approached the lantern, he noticed that it was covered in vines and leaves, making it difficult to see inside.
Determined to uncover the truth behind the lantern's secrets, Felix carefully removed the vines and leaves with _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm sorry, but I don't have information on your work history. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.3239, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I remember your name. It's Jane. ❌ WRONG-FETCH _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.8135, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I can help you with that. Do you have a bike? _[blend: B* rho 0.1338, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a little tired, but I'm up and about. _(recalled: User: I made a big pot of soup yesterday.)_ _[blend: B* rho 0.1631, not fired]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Emily. ❌ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but as an AI language model, I don't have access to personal information about individuals. However, you can find out the name of your cat by checking their registration papers or contacting the shelter where they were adopted from. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a bowl of chicken noodle soup. FALSE invented _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** I'm a digital brain, but you can call me Brainy. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew is a freelance graphic designer. He works on various projects for different clients, creating logos, websites, and other visual content. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is the tiger. FALSE invented _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the decreasing amount of sunlight and cooler temperatures. As the days get shorter, the trees stop producing chlorophyll, which is what gives leaves their green colour. Without chlorophyll, other pigments like carotenoids and anthocyanins become more visible, resulting in the vibrant colours we see in autumn. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain, a highly intelligent and advanced artificial intelligence system designed to assist with various tasks and provide information. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Jack. _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure! How about reading a book or watching a movie? _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a 2017 Ford Fusion. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in New York City. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** I'm sorry, but as an AI language model, I don't have personal preferences or emotions. However, I can provide you with some information about the color red. Red is a warm and vibrant color that is often associated with passion, energy, and excitement. It is also a symbol of love and romance in many cultures. _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Whiskers. ❌ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** I'm sorry, but I don't have information about your sister. Can you please provide more details or context? ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Your dog is called 'Max'. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** I'm sorry, but as an AI language model, I don't have access to personal information about you. However, you can ask me questions about cars or anything else related to technology and get helpful answers. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called "Peach." _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** My neighbour is called Bill. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** I'm sorry, but I don't have access to personal information about your neighbours. Is there anything else I can help you with? ❌ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One of the best ways to stay focused is to create a routine. This means setting aside specific times for work, study, and relaxation. It also means avoiding distractions like social media or TV during those times. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You are in a town called "town". ❌ _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! How about you? _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Your dog's name is Boo. ❌ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he soon realized that he had gotten lost. He looked around and saw that he was surrounded by tall trees and bushes. He felt scared and confused, but he knew that he had to find his way back home.
He started walking in different directions, hoping to find a path or some landmarks to help him navigate his way back _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known for his quick wit and cunning ways. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a lost traveler.
Felix was intrigued by the lantern's mysterious glow and decided to investigate further. As he approached the lantern, he noticed that it was covered in vines and leaves, making it difficult to see inside.
Determined to uncover the truth behind the lantern's secrets, Felix carefully removed the vines and leaves with _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work for a company called Verily. ❌ _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! I remember your name is "U". ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I can help you with that. Do you have a bike? _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I had a wonderful night's sleep and woke up feeling refreshed. How about you? _[blend: B* not read, not fired]_
