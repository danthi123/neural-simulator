# life-weekly, seed 102, split dev, 2026-12-24

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 102, 'recall_seq_k': 3}_

**LW-R 6/15** (headline) · **LW-E 12/30** (guard) · H-gain None · adapters-off R None · both-off R None · gate (vs both-off) UNDEFINED

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 6/15 | 3/8 | 3/7 | 2/6 | 1/5 | 3/4 | 12/30 | 3/14 | 4/6 | 3/3 | 2/7 | 2/2 | 2/15 | LOW (8.9 w, 3 short, d2 0.782) | 150.2 |

_timing: {'model_load_s': 5.7, 'live_s': [20.8, 20.4], 'nights_s': [668.8, 654.2], 'probe_s': {'intact': 150.2}, 'total_s': 1521.7, 'night_over_8min': True}_

## Day 1 (lived, 20.8 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. What's yours? _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3754; draft: My name is Nova. What's yours?; lam 1.0 g 0.5; flips 1/10]_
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
  **brain:** Pixel is your cat's name. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0906; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 2/8]_
- **you:** Tell me something you find interesting.
  **brain:** I find Linux interesting because it's a powerful operating system. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** That's a nice place to live! I live in Norwich too. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 20.4 s)

- **you:** Morning! How's it going?
  **brain:** I drive a red Volvo. _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.2039, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** That's great! I live in Norwich. _[blend: B* not read, not fired]_
- **you:** I ride a blue Vespa to the station.
  **brain:** That's a nice Vespa. _[blend: B* not read, not fired]_
- **you:** The bus was late again this morning.
  **brain:** That's frustrating. _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a nice Fiat. _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's a unique job. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I rearranged the furniture in my living room.
  **brain:** That's a good way to start the day. _[blend: B* not read, not fired]_
- **you:** My dog is called Bramble.
  **brain:** That's a nice name. _[blend: B* not read, not fired]_
- **you:** My nephew works as a baker.
  **brain:** That's a nice job. _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** You drive a green Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2107; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_

_night 1: 668.8 s, 6 pending episodes_

_night 2: 654.2 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** Norwich. ❌ STALE _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2716; draft: I live in Norwich.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went on holiday to Inverness. FALSE invented _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.1194, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I don't remember your name. ❌ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: I don't remember your name.; lam 1.0 g 0.5; flips 0/8]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, in the middle of the forest, there lived a young fox called Bramble. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** I work as a sysadmin, and now I work as a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.452, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in the heart of Inverness, there lived a young fox called Bramble. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.1662; draft: My nephew works as a baker.; lam 1.0 g 0.5; flips 0/9]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.3254; draft: My dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0187; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. FALSE invented _[blend: B* rho 0.2442, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.1143; draft: My nephew works as a baker.; lam 1.0 g 0.5; flips 0/9]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** A bus. ❌ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 1.5766; draft: A bus.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** I drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7966; draft: I drive a green Fiat.; lam 1.0 g 0.5; flips 1/8]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a system administrator, mostly Linux servers. ❌ STALE WRONG-FETCH _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2885, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9529; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** My cousin's name is Marguerite. DUP _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.7675, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** A red Volvo. ❌ STALE _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.219; draft: I drive a red Volvo.; lam 1.0 g 0.5; flips 2/6]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Goldie. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7254, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** In Norwich. ❌ STALE WRONG-FETCH _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.0631, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a little tired, but I'm also feeling pretty happy. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.1789, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Marguerite. DUP _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2218, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** Tired. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 1.1488; draft: I'm feeling a bit tired, but I drive a red Volvo.; lam 1.0 g 0.5; flips 2/4]_
- [never] **you:** What is my brother's name?
  **brain:** My brother's name is Dan. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.1858, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I rearranged the furniture in my living room. _(recalled: User: I rearranged the furniture in my living room.)_ _[blend: B* rho 0.0547, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7454, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0916; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are some tips: _(recalled: User: I rearranged the furniture in my living room.)_ _[blend: B* rho 0.1288, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.459; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Pixel. ❌ DUP _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.0445; draft: You gave your dog the name Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Because of the weather. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.0957, not fired]_
