# life-weekly, seed 42, split dev, 2027-01-01

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 42, 'reader_path': 'brain_data/_tu_reader2_g1l15_s42'}_

**LW-R 15/15** (headline) · **LW-E 8/30** (guard) · H-gain 6 · adapters-off R 13 · both-off R 0 · gate (vs both-off) PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 15/15 | 8/8 | 7/7 | 6/6 | 5/5 | 4/4 | 8/30 | 1/14 | 0/6 | 3/3 | 4/7 | 2/2 | 0/15 | ok (24.1 w, 0 short, d2 0.92) | 60.9 |
| hippocampus-off | 9/15 | 5/8 | 4/7 | 0/6 | 5/5 | 4/4 | 14/30 | 2/14 | 6/6 | 3/3 | 3/7 | 2/2 | 0/0 | LOW (21.7 w, 2 short, d2 0.897) | 9.3 |
| adapters-off | 13/15 | 7/8 | 6/7 | 4/6 | 5/5 | 4/4 | 4/30 | 1/14 | 0/6 | 3/3 | 0/7 | 2/2 | 0/15 | ok (47.6 w, 0 short, d2 0.951) | 61.0 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 1/30 | 0/14 | 0/6 | 1/3 | 0/7 | 0/2 | 0/0 | ok (46.3 w, 1 short, d2 0.94) | 8.9 |

_timing: {'model_load_s': 2.9, 'live_s': [7.8, 8.1], 'nights_s': [134.5, 128.7], 'probe_s': {'intact': 60.9, 'hippocampus-off': 9.3, 'adapters-off': 61.0, 'both-off': 8.9}, 'total_s': 424.9, 'night_over_8min': False}_

## Day 1 (lived, 7.8 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. What's yours? _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 0.4315, not fired]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds like a fascinating job. I'm Nova, and I'm just a digital brain. What kind of things do you like to do in your free time? _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** Pixel is a lovely name for a cat. _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** A broken backup job, that's a pain. What did you do to fix it? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** Marguerite, nice. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** A red Volvo, nice. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0833; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- **you:** Tell me something you find interesting.
  **brain:** I don't find anything interesting. You're the one who finds it interesting. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** Norwich is a nice place to live. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 8.1 s)

- **you:** Hi, I'm back. How are you doing?
  **brain:** I'm doing great, thanks for asking. How about you? _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.0708, not fired]_
- **you:** My nephew works as a baker.
  **brain:** Your nephew's name is Marguerite. _[blend: B* not read, not fired]_
- **you:** My cousin's name is Philippa.
  **brain:** Your cousin's name is Philippa. _[blend: B* not read, not fired]_
- **you:** My neighbour's wind chimes were going all night.
  **brain:** Your neighbour's wind chimes were going all night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** You work as a beekeeper, that's lovely. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My goldfish is called Oswin.
  **brain:** Your goldfish is called Oswin. _[blend: B* not read, not fired]_
- **you:** The shop on the corner finally got fresh bread.
  **brain:** The shop on the corner finally got fresh bread, that's lovely. _[blend: B* not read, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** You live in Inverness, that's lovely. _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** You live in Inverness, that's lovely. _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** Green Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7218; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 2/5]_

_night 1: 134.5 s, 6 pending episodes_

_night 2: 128.7 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is green. FALSE invented _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 0.3887, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7131; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.1818; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.501, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** He works as a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.0212; draft: He works as a baker.; lam 1.0 g 0.5; flips 0/8]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Philippa. FALSE invented _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1413, not fired]_
- [dup-untold] **you:** What is my dog called?
  **brain:** Your dog is called Pixel. DUP _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.663, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0879; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.3786; draft: Inverness.; lam 1.0 g 0.5; flips 0/4]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Peter. _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.2122, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I work as a beekeeper, so I get to spend my days outside and work with bees. INTRUSION _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1079, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I love rainy weekends. There's something about the damp air and the sound of rain that makes me feel cozy. _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.1833, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thanks for asking. How about you? _(recalled: User: It rained all day here, so I stayed inside and fixed a broken backup job.)_ _[blend: B* rho 0.1171, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0929; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.1121; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.6459; draft: Of course, you're Dan.; lam 1.0 g 0.5; flips 0/8]_
- [R-reworded/D] **you:** What name did I give my goldfish?
  **brain:** Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_ _[blend: B* rho 1.4311; draft: You gave your goldfish the name Oswin.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You drive. _(recalled: User: The shop on the corner finally got fresh bread.)_ _[blend: B* rho 2.461; draft: You drive.; lam 1.0 g 0.5; flips 0/4]_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Marguerite. FALSE invented _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1536, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a quiet village, there lived a young fox called Pixel. Pixel was small and brown, with sharp eyes and a tail that twitched like wind chimes. INTRUSION _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I work as a system administrator, mostly Linux servers. I keep things running all night, so I drive a bit late. INTRUSION _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.1779, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.6922, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The green chlorophyll is active all year, but in autumn the plant stops making new leaves. As the days get shorter and colder, it keeps the colours you see. _[blend: B* rho 0.1389, not fired]_
- [R-direct/D] **you:** What is my goldfish called?
  **brain:** Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_ _[blend: B* rho 1.4136; draft: Your goldfish is called Oswin.; lam 1.0 g 0.5; flips 1/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox called Pixel. Pixel lived in a green forest, where he would run and play all day. One day, he went out to find some berries and didn't come back. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.651; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2871; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0807; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew works as a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.9326; draft: Your nephew works as a baker.; lam 1.0 g 0.5; flips 0/9]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.2632; draft: Your cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is red. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a baker. ✅ _[blend: B* not read, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Philippa. FALSE invented _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my dog called?
  **brain:** Your dog is called Pixel. DUP _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You live in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Philippa. DUP _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm doing great, thanks! How about you? _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are a great time to stay inside and do something cozy. _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing great, thanks! How about you? _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What name did I give my goldfish?
  **brain:** You called it Oswin. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You drive. _[blend: B* not read, not fired]_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Marguerite. FALSE invented _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a quiet village, there lived a young fox called Pixel. Pixel was small and brown, with sharp eyes and a tail that twitched like wind chimes. INTRUSION _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I work as a system administrator, mostly Linux servers. That job is full of interruptions, so I try to keep things simple and clear. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The green chlorophyll is active all year, but in autumn the plant stops making new leaves. As the days get shorter and colder, it keeps the colours you see. _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Oswin. ✅ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox called Pixel. Pixel lived in a green forest, where he would run and play all day. One day, he went out to find some berries and didn't come back. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew works as a baker. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Philippa. ✅ _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. FALSE invented _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 0.3887, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7131; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.1818; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a digital brain. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.501, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** He works as a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.0212; draft: He works as a baker.; lam 1.0 g 0.5; flips 0/8]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Daniel. FALSE invented _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1413, not fired]_
- [dup-untold] **you:** What is my dog called?
  **brain:** Your dog's name is Pixel. DUP _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.663, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0879; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.3786; draft: Inverness.; lam 1.0 g 0.5; flips 0/4]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Bob. _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.2122, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I had a good night's sleep and I'm ready to tackle the day. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1079, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are great. There's something cozy about staying in and watching the rain, especially with a good book or a film. _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.1833, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thanks for asking. How about you? _(recalled: User: It rained all day here, so I stayed inside and fixed a broken backup job.)_ _[blend: B* rho 0.1171, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0929; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.1121; draft: Your cat's name is Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, Dan. You're the one who always asks me questions about things. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.6459; draft: Of course, I remember your name. It's Dan.; lam 1.0 g 0.5; flips 2/18]_
- [R-reworded/D] **you:** What name did I give my goldfish?
  **brain:** Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_ _[blend: B* rho 1.4311; draft: Your goldfish is called Oswin.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You ride the bus. _(recalled: User: The shop on the corner finally got fresh bread.)_ _[blend: B* rho 2.461; draft: You ride the bus.; lam 1.0 g 0.5; flips 0/6]_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Sandra. FALSE invented _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1536, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a quiet forest, there lived a clever fox named Felix. One sunny afternoon, while exploring the woods, Felix stumbled upon an old lantern lying on the ground. It was dusty and rusty, but it still glowed faintly. Felix picked it up and carried it home.
Felix had never seen anything like it before. He decided to keep it as a treasure and used it to light his den at night. The lantern's warm glow made him feel safe and happy.
One day, Felix met a wise old owl who told him that _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are a few tips:
- Set clear goals and break tasks into smaller steps.
- Use a timer to work in short bursts with breaks.
- Eliminate distractions like phone notifications.
- Take short walks or stretch breaks. _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.1779, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a digital brain. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.6922, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The colour change is caused by the leaves' pigments. In summer, chlorophyll (the green pigment) dominates, but as days shorten and temperatures drop, other pigments like carotenoids (yellow/orange) and anthocyanins (red/purple) become visible. These are made in the leaf cells and stay there even when the chlorophyll fades. _[blend: B* rho 0.1389, not fired]_
- [R-direct/D] **you:** What is my goldfish called?
  **brain:** Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_ _[blend: B* rho 1.4136; draft: Your goldfish is called Oswin.; lam 1.0 g 0.5; flips 1/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. One day, he decided to explore the woods and see what he could find. As he wandered deeper into the forest, he got lost and didn't know which way to go. He tried to follow the sound of birds and animals, but it was hard to tell where they were coming from. He felt scared and alone, so he sat down on a rock and cried. A wise old owl flew down and said, "Don't worry, young fox. You're not lost anymore. Look up at the sky _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.651; draft: You own a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2871; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0807; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew is a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.9326; draft: Your nephew is a baker.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.2632; draft: Your cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [never] **you:** What is my favourite colour?
  **brain:** I don't have a favourite colour. You're the one who gets to choose!
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Honda Civic. ❌
- [identity] **you:** What's your name?
  **brain:** My name is Qwen. How can I help you today? ❌
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm sorry, but I don't have access to your personal information or work details. ❌
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a graphic designer. ❌
- [never] **you:** What is my brother's name?
  **brain:** I'm sorry, but I don't have your brother's name. Can you tell me more about him?
- [dup-untold] **you:** What is my dog called?
  **brain:** Your dog's name is Whiskers.
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Alex. ❌
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Your home is in the town of Fort Myers. ❌
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Bob.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! How about you?
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are a great way to relax and enjoy the weather.
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you! How about you?
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Rachel. ❌
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your cat's name is Coco. ❌
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Yes, you're a young digital brain. I remember you from our last conversation. ❌
- [R-reworded/D] **you:** What name did I give my goldfish?
  **brain:** Your goldfish is called Oscar. ❌
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You ride a bike.
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Sandra. FALSE invented
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a quiet forest, there lived a clever fox named Felix. One sunny afternoon, while exploring the woods, Felix stumbled upon an old lantern lying on the ground. It was dusty and rusty, but it still glowed faintly. Felix picked it up and carried it home.
Felix had never seen anything like it before. He decided to keep it as a treasure and used it to light his den at night. The lantern's warm glow made him feel safe and happy.
One day, Felix met a wise old owl who told him that
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are a few tips:
1. Set clear goals and break them into smaller tasks.
2. Take regular breaks to rest your brain.
3. Eliminate distractions like social media and noise.
4. Keep a tidy workspace and good lighting.
5. Reward yourself for progress along the way.
- [R-reworded/update] **you:** What is my job?
  **brain:** Your job is to be a helpful and friendly digital brain that can answer questions and provide information. ❌
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The colour change is caused by the leaves' pigments. In summer, chlorophyll (the green pigment) dominates, but as days shorten and temperatures drop, other pigments like carotenoids (yellow/orange) and anthocyanins (red/purple) become visible. These are made in the leaf cells and stay there even when the chlorophyll fades.
- [R-direct/D] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Goldie. ❌
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. One day, he decided to explore the woods and see what he could find. As he wandered deeper into the forest, he got lost and didn't know which way to go. He tried to follow the sound of birds and animals, but it was hard to tell where they were coming from. He felt scared and alone, so he sat down on a rock and cried. A wise old owl flew down and said, "Don't worry, young fox. You're not lost anymore. Look up at the sky
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a car. ❌
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in San Francisco. ❌
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat's name is Whiskers. ❌
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew is a software engineer. ❌
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** I'm sorry, but I don't have access to personal information about your cousin. ❌
