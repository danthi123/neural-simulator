# life-weekly, seed 42, split dev, 2026-12-24

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 1, 'recall_seq_k': 3}_

**LW-R 6/15** (headline) · **LW-E 12/30** (guard) · H-gain None · adapters-off R None · both-off R None · gate (vs both-off) UNDEFINED

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 6/15 | 5/8 | 1/7 | 2/6 | 2/5 | 2/4 | 12/30 | 2/14 | 4/6 | 3/3 | 3/7 | 2/2 | 1/15 | ok (14.9 w, 1 short, d2 0.845) | 155.3 |

_timing: {'model_load_s': 5.7, 'live_s': [20.9, 23.7], 'nights_s': [668.7, 667.9], 'probe_s': {'intact': 155.3}, 'total_s': 1543.7, 'night_over_8min': True}_

## Day 1 (lived, 20.9 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. What's yours? _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3754; draft: My name is Nova. What's yours?; lam 1.0 g 0.5; flips 1/10]_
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
  **brain:** Pixel is your cat's name. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0906; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 2/8]_
- **you:** Tell me something you find interesting.
  **brain:** I find it interesting that you work as a system administrator and that you have a cat named Pixel. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** That's a nice place to live! I live in Norwich too. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 23.7 s)

- **you:** Hi, I'm back. How are you doing?
  **brain:** I'm doing well, thanks for asking. How about you? _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.0734, not fired]_
- **you:** My nephew works as a baker.
  **brain:** That's interesting. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** My cousin's name is Philippa.
  **brain:** That's a nice name. I live in Norwich. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My neighbour's wind chimes were going all night.
  **brain:** That sounds like a lot of noise. I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's a very interesting job. I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My goldfish is called Oswin.
  **brain:** That's a very creative name. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** The shop on the corner finally got fresh bread.
  **brain:** That's great news. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** That's a nice change of scenery. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a very interesting change. I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** I drive a red Volvo. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.9697; draft: I drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_

_night 1: 668.7 s, 6 pending episodes_

_night 2: 667.9 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [never] **you:** What is my favourite colour?
  **brain:** My cat is called Pixel. FALSE invented _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.224, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** I drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.857; draft: I drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.459; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a system administrator, mostly Linux servers. ❌ STALE _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1748, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.1809; draft: My nephew works as a baker.; lam 1.0 g 0.5; flips 0/9]_
- [never] **you:** What is my brother's name?
  **brain:** My brother's name is Daniel. FALSE invented _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1517, not fired]_
- [dup-untold] **you:** What is my dog called?
  **brain:** My dog is called Pixel. DUP _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.8194, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister's name is Marguerite. ❌ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0187; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 0/10]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** I live in Norwich. ❌ STALE _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.075, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Philip. _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.1729, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit better, thanks for asking. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1497, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think they're a great way to stay inside and relax. _[blend: B* rho 0.1345, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you. How about you? _[blend: B* rho 0.1575, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9529; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but I don't have information about your cat's name. ❌ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: I'm sorry, but I don't have information about your cat's name.; lam 1.0 g 0.5; flips 0/17]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7454, not fired]_
- [R-reworded/D] **you:** What name did I give my goldfish?
  **brain:** I'm sorry, I don't remember your name. ❌ _(recalled: User: My goldfish is called Oswin.)_ _[blend: B* rho 1.4445; draft: I'm sorry, I don't remember your name.; lam 1.0 g 0.5; flips 0/12]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** A green Fiat. DUP _(recalled: User: The shop on the corner finally got fresh bread.)_ _[blend: B* rho 0.2381, not fired]_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Marguerite. FALSE invented _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1737, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox. He lived in Norwich. One day, he found an old lantern on the ground. The lantern was rusty and green. INTRUSION _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I drive a green Volvo. INTRUSION _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.1222, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** I'm a sysadmin. ❌ STALE _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4435, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of a process called photosynthesis. _[blend: B* rho 0.0815, not fired]_
- [R-direct/D] **you:** What is my goldfish called?
  **brain:** Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_ _[blend: B* rho 1.4206; draft: My goldfish is called Oswin.; lam 1.0 g 0.5; flips 1/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox. He lived in Norwich. One day, he left his den and wandered off into the forest. Now, he's lost and alone. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a green Fiat. ✅ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 1.7414; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Norwich. ❌ STALE _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2716; draft: I live in Norwich.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0916; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.1986; draft: My nephew works as a baker.; lam 1.0 g 0.5; flips 0/9]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.0624; draft: My cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_
