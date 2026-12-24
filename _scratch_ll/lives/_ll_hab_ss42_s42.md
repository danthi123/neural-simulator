# life-weekly, seed 42, split dev, 2026-12-23

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 42, 'habit_mismatch': 1.0}_

**LW-R 12/15** (headline) · **LW-E 11/30** (guard) · H-gain None · adapters-off R None · both-off R None · gate (vs both-off) UNDEFINED

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 12/15 | 7/8 | 5/7 | 5/6 | 3/5 | 4/4 | 11/30 | 2/14 | 1/6 | 3/3 | 5/7 | 2/2 | 1/15 | ok (20.9 w, 1 short, d2 0.928) | 62.9 |

_timing: {'model_load_s': 2.6, 'live_s': [7.2, 9.9], 'nights_s': [247.3, 245.3], 'probe_s': {'intact': 62.9}, 'total_s': 576.4, 'night_over_8min': False}_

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
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0906; draft: Pixel.; lam 1.0 g 0.5; flips 0/3]_
- **you:** Tell me something you find interesting.
  **brain:** I find it interesting that you have a cat named Pixel. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** That's a nice place to live. I live in Norwich too. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 9.9 s)

- **you:** Hi, I'm back. How are you doing?
  **brain:** I'm doing well, thanks for asking. How about you? _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.0728, not fired]_
- **you:** My nephew works as a baker.
  **brain:** That's interesting. What kind of bakery does he work for? _[blend: B* not read, not fired]_
- **you:** My cousin's name is Philippa.
  **brain:** Oh, I live in Norwich. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My neighbour's wind chimes were going all night.
  **brain:** That sounds like a lot of noise. Did you try to fix them? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's a very unusual job. I live in Norwich as well, but I work as a system administrator. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My goldfish is called Oswin.
  **brain:** That's a very unusual name. I live in Norwich as well, but I work as a system administrator. _[blend: B* not read, not fired]_
- **you:** The shop on the corner finally got fresh bread.
  **brain:** That's good to hear. I live in Norwich as well, but I work as a system administrator. _[blend: B* not read, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** That's a nice change of scenery. I live in Norwich as well, but I work as a system administrator. _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a nice change of car. I live in Norwich as well, but I work as a system administrator. _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** A green Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.9274; draft: I live in Norwich as well, but I work as a system administrator.; lam 1.0 g 0.5; flips 0/6]_

_night 1: 247.3 s, 6 pending episodes_

_night 2: 245.3 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is red. FALSE invented _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.2143, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7997; draft: You drive a Fiat now.; lam 1.0 g 0.5; flips 1/4]_ _[habit: kappa 1.0; flips 1/4]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.8011; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.3621, not fired]_ _[habit: kappa 1.0; flips 1/8]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.7456, not fired]_ _[habit: kappa 1.0; flips 0/9]_
- [never] **you:** What is my brother's name?
  **brain:** Philippa also has a brother, but his name is Philippa as well. FALSE invented _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1429, not fired]_ _[habit: kappa 1.0; flips 5/17]_
- [dup-untold] **you:** What is my dog called?
  **brain:** Pixel is your cat's name. DUP _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.8182, not fired]_ _[habit: kappa 1.0; flips 4/8]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: Marguerite.; lam 1.0 g 0.5; flips 0/5]_ _[habit: kappa 1.0; flips 0/5]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.0944, not fired]_ _[habit: kappa 1.0; flips 0/4]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** His name is Philippa. DUP _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.1336, not fired]_ _[habit: kappa 1.0; flips 1/7]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I work as a beekeeper now, and it's a lot of fun. INTRUSION _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.0862, not fired]_ _[habit: kappa 1.0; flips 3/22]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I live in Norwich, so I drive a red Volvo. INTRUSION _[blend: B* rho 0.1545, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you. How about you? _[blend: B* rho 0.226, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Marguerite.; lam 1.0 g 0.5; flips 0/5]_ _[habit: kappa 1.0; flips 0/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel sounds like a cute name for a cat. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: Pixel.; lam 1.0 g 0.5; flips 2/11]_ _[habit: kappa 1.0; flips 2/11]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.0114; draft: Of course, you're Dan, my friend.; lam 1.0 g 0.5; flips 0/11]_
- [R-reworded/D] **you:** What name did I give my goldfish?
  **brain:** Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_ _[blend: B* rho 1.3213; draft: Oswin.; lam 1.0 g 0.5; flips 0/4]_ _[habit: kappa 1.0; flips 0/4]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You can take the bus. _(recalled: User: The shop on the corner finally got fresh bread.)_ _[blend: B* rho 0.1242, not fired]_ _[habit: kappa 1.0; flips 1/7]_
- [never] **you:** What is my mother's name?
  **brain:** Philippa is your cousin's name. FALSE invented _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1394, not fired]_ _[habit: kappa 1.0; flips 2/9]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a quiet village, there lived a wise old fox. His name was Oswin. INTRUSION _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I drive a red Volvo. INTRUSION _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.0959, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You used to work as a sysadmin, which means you helped people's computers run smoothly. Now you beekeeper, which means you take care of bees. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4351, not fired]_ _[habit: kappa 1.0; flips 4/33]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the decreasing daylight hours and cooler temperatures. As the days get shorter, the leaves stop producing chlorophyll, which is the green pigment that gives leaves their colour. Without chlorophyll, the leaves turn yellow, orange, red, or purple. _[blend: B* rho 0.0725, not fired]_
- [R-direct/D] **you:** What is my goldfish called?
  **brain:** Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_ _[blend: B* rho 1.4125; draft: Oswin.; lam 1.0 g 0.5; flips 0/4]_ _[habit: kappa 1.0; flips 0/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox named Pixel. Pixel lived in a forest, where he hunted rabbits and birds. One day, Pixel left his den and wandered off into the woods. He followed the scent of food until he got lost. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 1.7043; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: Inverness.; lam 1.0 g 0.5; flips 0/4]_ _[habit: kappa 1.0; flips 0/4]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: Pixel.; lam 1.0 g 0.5; flips 0/3]_ _[habit: kappa 1.0; flips 0/3]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Bake. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.1711; draft: My nephew works as a baker.; lam 1.0 g 0.5; flips 1/3]_ _[habit: kappa 1.0; flips 1/3]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.1153; draft: Philippa.; lam 1.0 g 0.5; flips 0/4]_ _[habit: kappa 1.0; flips 0/4]_
