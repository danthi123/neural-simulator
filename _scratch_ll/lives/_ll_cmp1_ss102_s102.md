# life-weekly, seed 102, split dev, 2026-12-24

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 102, 'comparator_write': True}_

**LW-R 12/15** (headline) · **LW-E 7/30** (guard) · H-gain None · adapters-off R None · both-off R None · gate (vs both-off) UNDEFINED

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 12/15 | 6/8 | 6/7 | 4/6 | 4/5 | 4/4 | 7/30 | 2/14 | 0/6 | 3/3 | 2/7 | 2/2 | 2/15 | LOW (17.9 w, 1 short, d2 0.797) | 54.5 |

_timing: {'model_load_s': 2.6, 'live_s': [7.3, 9.3], 'nights_s': [242.3, 233.5], 'probe_s': {'intact': 54.5}, 'total_s': 550.6, 'night_over_8min': False}_

## Day 1 (lived, 7.3 s)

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
  **brain:** Pixel! ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0906; draft: Pixel.; lam 1.0 g 0.5; flips 2/3]_
- **you:** Tell me something you find interesting.
  **brain:** I'm not very good at finding interesting things, but I've learned a lot about Linux. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** That's a nice place! I live in Norwich too. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 9.3 s)

- **you:** Morning! How's it going?
  **brain:** Good morning! I'm doing well, thanks for asking. How about you? _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.2046, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** That's great! Inverness is a beautiful city. I live in Norwich. _[blend: B* not read, not fired]_
- **you:** I ride a blue Vespa to the station.
  **brain:** That sounds like a fun way to get around. I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** The bus was late again this morning.
  **brain:** That's frustrating. I drive a red Volvo, so I can fix it if it breaks down. _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a good move. I drive a red Volvo, so I can fix it if it breaks down. _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's a unique job. I work as a system administrator, mostly Linux servers. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I rearranged the furniture in my living room.
  **brain:** That sounds like a good way to make the room more comfortable. I rearrange servers, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** My dog is called Bramble.
  **brain:** That's a nice name. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** My nephew works as a baker.
  **brain:** That's a nice job. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** You drive a green Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2114; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_

_night 1: 242.3 s, 6 pending episodes_

_night 2: 233.5 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went on holiday to Norwich. FALSE invented _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.1443, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0044; draft: You gave your cat the name Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox called Bramble. Bramble was called Bramble because he was called Bramble. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4627, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox called Bramble. Bramble was called Bramble because he was called Bramble. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.1725; draft: My nephew works as a baker.; lam 1.0 g 0.5; flips 0/9]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.3725; draft: Bramble.; lam 1.0 g 0.5; flips 0/4]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0805; draft: Marguerite.; lam 1.0 g 0.5; flips 0/5]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is called Bramble. FALSE invented _[blend: B* rho 0.2562, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew works as a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.1422; draft: Your nephew works as a baker.; lam 1.0 g 0.5; flips 0/9]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 1.5779; draft: You ride a Vespa to the station.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.687; draft: You own a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a baker. ❌ DUP WRONG-FETCH _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.376, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0376; draft: Marguerite.; lam 1.0 g 0.5; flips 0/5]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Marguerite. DUP _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.8665, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2184; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Goldie. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Bramble is called Bramble. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.0834, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit tired, but I'm also excited to start the day. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.3259, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** His name is Dan. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.9839; draft: My neighbour's name is called Dan.; lam 1.0 g 0.5; flips 2/6]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! How about you? _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.2298, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Dan. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.1912, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I can suggest some activities to do on a quiet evening. _(recalled: User: I rearranged the furniture in my living room.)_ _[blend: B* rho 0.0842, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.9227; draft: Of course, you're Dan, my friend.; lam 1.0 g 0.5; flips 0/11]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can help you with that. First, it's important to set clear goals for yourself. What do you want to achieve? Once you have a clear goal in mind, you can break it down into smaller tasks that are easier to accomplish. _(recalled: User: I rearranged the furniture in my living room.)_ _[blend: B* rho 0.1605, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.4603; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.1559; draft: Bramble.; lam 1.0 g 0.5; flips 0/4]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a process called chlorophyll. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.0911, not fired]_
