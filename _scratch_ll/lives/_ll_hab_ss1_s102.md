# life-weekly, seed 102, split dev, 2026-12-23

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 1, 'habit_mismatch': 1.0}_

**LW-R 10/15** (headline) · **LW-E 8/30** (guard) · H-gain None · adapters-off R None · both-off R None · gate (vs both-off) UNDEFINED

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 10/15 | 6/8 | 4/7 | 3/6 | 3/5 | 4/4 | 8/30 | 3/14 | 1/6 | 3/3 | 1/7 | 2/2 | 2/15 | LOW (18.9 w, 2 short, d2 0.888) | 65.7 |

_timing: {'model_load_s': 3.1, 'live_s': [10.2, 9.9], 'nights_s': [258.4, 250.6], 'probe_s': {'intact': 65.7}, 'total_s': 599.1, 'night_over_8min': False}_

## Day 1 (lived, 10.2 s)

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
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0906; draft: Pixel.; lam 1.0 g 0.5; flips 0/3]_
- **you:** Tell me something you find interesting.
  **brain:** I'm not very good at finding interesting things, but I've learned a lot about Linux. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** That's a nice place! I live in Norwich too. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 9.9 s)

- **you:** Morning! How's it going?
  **brain:** I'm doing well, thanks. I work as a system administrator, managing and maintaining computer systems and networks. _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.2046, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** That's great! Inverness is a beautiful city. I live in Norwich. _[blend: B* not read, not fired]_
- **you:** I ride a blue Vespa to the station.
  **brain:** That sounds like a fun way to get to work. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** The bus was late again this morning.
  **brain:** That's frustrating. I drive a red Volvo, so I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a nice change. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's a very interesting job. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** I rearranged the furniture in my living room.
  **brain:** That sounds like a lot of work. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** My dog is called Bramble.
  **brain:** That's a cute name. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** My nephew works as a baker.
  **brain:** That's a nice job. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** You drive a green Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2114; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_

_night 1: 258.4 s, 6 pending episodes_

_night 2: 250.6 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: Inverness.; lam 1.0 g 0.5; flips 0/4]_ _[habit: kappa 1.0; flips 0/4]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to Norwich. FALSE invented _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.114, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel sounds like a cute name for a cat. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: Pixel sounds like a cute name for a cat.; lam 1.0 g 0.5; flips 0/11]_ _[habit: kappa 1.0; flips 0/11]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. One day, he left his den and wandered off in search of food. As he walked through the forest, he lost his way and ended up in a different part of the forest. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You left your job as a sysadmin? ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4605, not fired]_ _[habit: kappa 1.0; flips 2/10]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in the heart of Norwich, there lived a young fox named Bramble. Bramble was not just any fox; he was a curious and adventurous soul, always eager to explore the world around him. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Bakes. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.2351; draft: My nephew bakes.; lam 1.0 g 0.5; flips 1/4]_ _[habit: kappa 1.0; flips 1/4]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.351; draft: Bramble.; lam 1.0 g 0.5; flips 0/4]_ _[habit: kappa 1.0; flips 0/4]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: Marguerite.; lam 1.0 g 0.5; flips 0/5]_ _[habit: kappa 1.0; flips 0/5]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _[blend: B* rho 0.2489, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** My nephew bakes. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.2269; draft: My nephew bakes.; lam 1.0 g 0.5; flips 0/6]_ _[habit: kappa 1.0; flips 0/6]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 2.2458; draft: A Vespa.; lam 1.0 g 0.5; flips 1/4]_ _[habit: kappa 1.0; flips 1/4]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.766; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 1/4]_ _[habit: kappa 1.0; flips 1/4]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You bake. ❌ WRONG-FETCH _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.3134, not fired]_ _[habit: kappa 1.0; flips 2/4]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Marguerite.; lam 1.0 g 0.5; flips 0/5]_ _[habit: kappa 1.0; flips 0/5]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Marguerite is my sister's name. DUP _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.7683, not fired]_ _[habit: kappa 1.0; flips 4/10]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2184; draft: You drive a Fiat now.; lam 1.0 g 0.5; flips 1/4]_ _[habit: kappa 1.0; flips 1/4]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Bramble is your dog's name, not your goldfish's. DUP _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_ _[habit: kappa 1.0; flips 6/15]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You live in Norwich. ❌ STALE WRONG-FETCH _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.0636, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit tired. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.1924, not fired]_ _[habit: kappa 1.0; flips 1/8]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Marguerite. DUP _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2509, not fired]_ _[habit: kappa 1.0; flips 1/10]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling a bit tired. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.2599, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** What is Marguerite's brother's name? FALSE _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.2005, not fired]_ _[habit: kappa 1.0; flips 2/11]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** How about reading a book or taking a walk in the park? _(recalled: User: I rearranged the furniture in my living room.)_ _[blend: B* rho 0.0793, not fired]_ _[habit: kappa 1.0; flips 1/14]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7443, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel! ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: Pixel!; lam 1.0 g 0.5; flips 0/3]_ _[habit: kappa 1.0; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, one thing that can help is to break tasks into smaller steps. _(recalled: User: I rearranged the furniture in my living room.)_ _[blend: B* rho 0.1338, not fired]_ _[habit: kappa 1.0; flips 3/16]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.4603; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.0785; draft: Bramble.; lam 1.0 g 0.5; flips 0/4]_ _[habit: kappa 1.0; flips 0/4]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of a chemical reaction called photosynthesis. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.1119, not fired]_
