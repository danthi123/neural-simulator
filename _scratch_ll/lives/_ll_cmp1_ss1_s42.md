# life-weekly, seed 42, split dev, 2026-12-24

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 1, 'comparator_write': True}_

**LW-R 10/15** (headline) · **LW-E 7/30** (guard) · H-gain None · adapters-off R None · both-off R None · gate (vs both-off) UNDEFINED

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 10/15 | 6/8 | 4/7 | 4/6 | 3/5 | 3/4 | 7/30 | 2/14 | 2/6 | 3/3 | 0/7 | 2/2 | 1/15 | LOW (11.7 w, 2 short, d2 0.813) | 53.7 |

_timing: {'model_load_s': 2.7, 'live_s': [7.2, 9.2], 'nights_s': [241.6, 240.9], 'probe_s': {'intact': 53.7}, 'total_s': 556.4, 'night_over_8min': False}_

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
  **brain:** Pixel! ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0906; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 2/3]_
- **you:** Tell me something you find interesting.
  **brain:** I find it interesting that you work as a system administrator and that you have a cat named Pixel. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** That's a nice place to live! I live in Norwich too. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 9.2 s)

- **you:** Hi, I'm back. How are you doing?
  **brain:** I'm doing well, thanks for asking. How about you? _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.0728, not fired]_
- **you:** My nephew works as a baker.
  **brain:** That's interesting. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** My cousin's name is Philippa.
  **brain:** That's a nice name. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** My neighbour's wind chimes were going all night.
  **brain:** That sounds like a peaceful night. I work as a system administrator, mostly Linux servers. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's a unique job. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** My goldfish is called Oswin.
  **brain:** That's a nice name. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** The shop on the corner finally got fresh bread.
  **brain:** That sounds like a good day. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** That's a nice change of pace. I work as a system administrator, mostly Linux servers. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a good change. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.9497; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 1/4]_

_night 1: 241.6 s, 6 pending episodes_

_night 2: 240.9 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.2151, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.814; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.4603; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You're a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.3129, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** He bakes bread. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.2709; draft: He bakes bread.; lam 1.0 g 0.5; flips 0/6]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Philippa. FALSE invented _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1794, not fired]_
- [dup-untold] **you:** What is my dog called?
  **brain:** My dog is called Pixel. DUP _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.8182, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0805; draft: Marguerite.; lam 1.0 g 0.5; flips 0/5]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.073, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** I'm sorry, but I don't have information on your neighbour's name. _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.9839; draft: I'm sorry, but I don't have information on your neighbour's name.; lam 1.0 g 0.5; flips 1/17]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.3259, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think they're a great time to get some fresh air and enjoy the outdoors. _[blend: B* rho 0.1371, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you. How about you? _[blend: B* rho 0.1567, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0376; draft: Marguerite.; lam 1.0 g 0.5; flips 0/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel is a very nice name. ❌ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0044; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 2/8]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7577, not fired]_
- [R-reworded/D] **you:** What name did I give my goldfish?
  **brain:** Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_ _[blend: B* rho 3.6197; draft: Oswin.; lam 1.0 g 0.5; flips 0/4]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I'm a red Volvo. DUP _(recalled: User: The shop on the corner finally got fresh bread.)_ _[blend: B* rho 0.2586, not fired]_
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Philippa. FALSE invented _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.79, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** I sold the wind chimes last week; now they chime all night. _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can. One of the best ways to stay focused is to break your tasks into smaller, more manageable parts. _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.1541, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4529, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The wind chimes were going all night. _[blend: B* rho 0.0576, not fired]_
- [R-direct/D] **you:** What is my goldfish called?
  **brain:** Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_ _[blend: B* rho 3.8079; draft: Oswin.; lam 1.0 g 0.5; flips 0/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** I sold the wind chimes last week; now they chime all night. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 1.7346; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Bake bread. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.2512; draft: My nephew's job is to bake bread.; lam 1.0 g 0.5; flips 2/4]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.2553; draft: Philippa.; lam 1.0 g 0.5; flips 0/4]_
