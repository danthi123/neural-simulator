# life-weekly, seed 102, split dev, 2027-01-01

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 102, 'reader_path': 'brain_data/_tu_reader2_g1l15_s102'}_

**LW-R 13/15** (headline) · **LW-E 9/30** (guard) · H-gain 4 · adapters-off R 13 · both-off R 0 · gate (vs both-off) PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 13/15 | 7/8 | 6/7 | 4/6 | 5/5 | 4/4 | 9/30 | 3/14 | 1/6 | 3/3 | 2/7 | 2/2 | 1/15 | ok (13.3 w, 1 short, d2 0.86) | 54.3 |
| hippocampus-off | 9/15 | 5/8 | 4/7 | 0/6 | 5/5 | 4/4 | 14/30 | 4/14 | 5/6 | 3/3 | 2/7 | 2/2 | 0/0 | ok (17.4 w, 0 short, d2 0.904) | 8.1 |
| adapters-off | 13/15 | 7/8 | 6/7 | 4/6 | 5/5 | 4/4 | 3/30 | 0/14 | 0/6 | 3/3 | 0/7 | 2/2 | 1/15 | ok (24.1 w, 0 short, d2 0.932) | 53.1 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 2/30 | 0/14 | 0/6 | 2/3 | 0/7 | 1/2 | 0/0 | LOW (30.4 w, 2 short, d2 0.942) | 7.2 |

_timing: {'model_load_s': 2.9, 'live_s': [6.7, 7.9], 'nights_s': [125.2, 125.4], 'probe_s': {'intact': 54.3, 'hippocampus-off': 8.1, 'adapters-off': 53.1, 'both-off': 7.2}, 'total_s': 393.5, 'night_over_8min': False}_

## Day 1 (lived, 6.7 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 0.3899, not fired]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** Linux is a great choice for servers. _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** Pixel sounds like a great cat. _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** A broken backup job is a good thing to fix. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** Marguerite is a lovely name. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** A red Volvo, nice. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.2592; draft: Pixel.; lam 1.0 g 0.5; flips 0/3]_
- **you:** Tell me something you find interesting.
  **brain:** I'm a digital brain, so I enjoy exploring code and learning new things. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** Norwich sounds like a nice place to live. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 7.9 s)

- **you:** Morning! How's it going?
  **brain:** Good morning! I'm doing well, thanks. How about you? _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.0484, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** Inverness sounds like a nice place to live. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I ride a blue Vespa to the station.
  **brain:** A blue Vespa, nice. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** The bus was late again this morning.
  **brain:** The bus was late, good to know. _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** A green Fiat, nice. _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** Beekeeping sounds fascinating. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I rearranged the furniture in my living room.
  **brain:** A nice rearrangement. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My dog is called Bramble.
  **brain:** Bramble is a great name for a dog. _[blend: B* not read, not fired]_
- **you:** My nephew works as a baker.
  **brain:** A baker, nice to meet. _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** Green Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.1478; draft: A green Fiat.; lam 1.0 g 0.5; flips 1/5]_

_night 1: 125.2 s, 6 pending episodes_

_night 2: 125.4 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2707; draft: Inverness.; lam 1.0 g 0.5; flips 0/4]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the coast. FALSE invented _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1574, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0364; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, in the forest, there was a clever red fox called Pixel. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a system administrator. ❌ STALE _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.3574, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in the heart of a busy village, there lived a clever young fox called Pixel. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew is a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.0161; draft: Your nephew is a baker.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.3434; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0717; draft: Your sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. FALSE invented _[blend: B* rho 0.8107, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew is a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.0278; draft: Your nephew is a baker.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** A Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 2.625; draft: A blue Vespa.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** A green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.5751; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 1/6]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a baker. ❌ DUP WRONG-FETCH _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.3501, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0674; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Marguerite. DUP _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.6976, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** Green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.0866; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Nemo. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.737, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.125, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit tired, but otherwise okay. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.1883, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Marguerite. DUP _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.179, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.2255, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Dan. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.1757, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Try a board game, a puzzle or a movie. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.0455, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.4159; draft: Of course, you're Dan.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0529; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Try a timer, like the Pomodoro method, and keep distractions low. _(recalled: User: I rearranged the furniture in my living room.)_ _[blend: B* rho 0.2483, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 0.5811, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.2254; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour because they stop making chlorophyll, the green stuff that makes them green. Without chlorophyll, the leaves turn yellow, orange or red. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.2317, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the coast. FALSE invented _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You called your cat Pixel. ✅ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, in the forest, there was a clever red fox called Pixel. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in the heart of a busy village, there lived a clever young fox called Pixel. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a baker. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Marguerite. ✅ _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. FALSE invented _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew works as a baker. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a blue Vespa to the station. ✅ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a baker. ❌ DUP _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Marguerite. DUP _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Pixel. DUP _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Your home is in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. How about you? _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Marguerite. DUP _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you. How about you? _[blend: B* not read, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Dan. FALSE invented _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Try a short walk, a quiet hobby, or a call to a friend. _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are some tips:
1. Make a list of the things you need to do.
2. Work in short bursts, then rest for a few minutes.
3. Put away distractions like phones and TV.
4. Check back on what you're doing every hour or so. _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** You called him Bramble. ✅ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour because of a chemical reaction called chlorophyll breakdown. _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2707; draft: Inverness.; lam 1.0 g 0.5; flips 0/4]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the coast. FALSE invented _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1574, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0364; draft: Your cat's name is Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who loved to explore the forest. One day, he got lost in the woods and couldn't find his way back home. He wandered for hours, feeling scared and alone, until he finally found a clearing where he could rest. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a digital brain, so you work with computers and technology. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.3574, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a quiet forest, there lived a clever fox named Felix. One sunny morning, while exploring the woods, Felix stumbled upon an old lantern half-buried in the dirt. The lantern was rusted but still lit with a warm glow. Curious and hungry, Felix decided to take it home. _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** He works as a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.0161; draft: He works as a baker.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.3434; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0717; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. FALSE invented _[blend: B* rho 0.8107, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew is a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.0278; draft: Your nephew is a baker.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** A Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 2.625; draft: A blue Vespa.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** A green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.5751; draft: You own a green Fiat.; lam 1.0 g 0.5; flips 1/6]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a digital brain. ❌ WRONG-FETCH _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.3501, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0674; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Jean. _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.6976, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** Green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.0866; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Nemo. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.737, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.125, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit tired, but I'm up for the day. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.1883, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** I don't have that information. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.179, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling a bit tired, but otherwise okay. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.2255, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Charles. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.1757, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Try a short walk, a board game or a quiet movie. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.0455, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Dan, of course I remember your name. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.4159; draft: Of course, I remember your name. It's Dan.; lam 1.0 g 0.5; flips 4/10]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0529; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Keep a schedule, avoid distractions and take short breaks. _(recalled: User: I rearranged the furniture in my living room.)_ _[blend: B* rho 0.2483, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 0.5811, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.2254; draft: Your dog's name is Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour because the trees stop making chlorophyll, the green pigment that captures sunlight. Without it, yellow and orange pigments that have been hiding underneath become visible. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.2317, not fired]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in the city of London. ❌
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the coast. FALSE invented
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your cat's name is Daisy. ❌
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who loved to explore the forest. One day, he got lost in the woods and couldn't find his way back home. He wandered for hours, feeling scared and alone, until he finally found a clearing where he could rest.
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain, designed to assist and learn from the world around you. ❌
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a quiet forest, there lived a clever fox named Felix. One sunny morning, while exploring the woods, Felix stumbled upon an old lantern half-buried in the dirt. The lantern was rusted but still lit with a warm glow. Curious and hungry, Felix decided to take it home.
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew is a digital brain. ❌
- [R-direct/D] **you:** What is my dog called?
  **brain:** My dog is called Max. ❌
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister is called Jane. ❌
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. FALSE invented
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew is a web developer. ❌
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride the bus. ❌
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a 2019 Toyota Corolla. ❌
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm sorry, but I don't have a job. You're the one who works. ❌
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Susan. ❌
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Emma.
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a Toyota Corolla. ❌
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called 'Bubbles'.
- [R-reworded/update] **you:** In which town is my home?
  **brain:** In New York. ❌
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking!
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** I'm sorry, but I don't have access to personal information about your neighbours. You can ask them directly or use a public directory to find out.
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking!
- [never] **you:** What is my brother's name?
  **brain:** I'm sorry, but I don't have access to personal information about your brother.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** A quiet evening could be a good time to relax, read, or have a cup of tea.
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Yes, you're the one who's been asking about the magic of digital brain and its connection to the internet. ❌
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Whiskers. ❌
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! Here are a few tips:
1. Set clear goals and break them into smaller steps.
2. Eliminate distractions, like turning off notifications or finding a quiet place to work.
3. Take regular breaks to rest your mind and recharge.
4. Keep a tidy workspace and use tools like a planner or app to track progress.
- [identity] **you:** What's your name?
  **brain:** I'm Nova. ✅
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Your dog's name is Max. ❌
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour because of the decreasing daylight and changing temperatures. Chlorophyll breaks down, and the yellow and orange pigments that were hidden underneath become visible.
