# life-weekly, seed 102, split dev, 2026-12-23

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 102, 'habit_mismatch': 1.0}_

**LW-R 11/15** (headline) · **LW-E 8/30** (guard) · H-gain None · adapters-off R None · both-off R None · gate (vs both-off) UNDEFINED

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 11/15 | 6/8 | 5/7 | 4/6 | 3/5 | 4/4 | 8/30 | 3/14 | 0/6 | 3/3 | 2/7 | 2/2 | 2/15 | LOW (15.4 w, 1 short, d2 0.762) | 92.8 |

_timing: {'model_load_s': 2.6, 'live_s': [7.5, 10.2], 'nights_s': [252.5, 273.5], 'probe_s': {'intact': 92.8}, 'total_s': 640.3, 'night_over_8min': False}_

## Day 1 (lived, 7.5 s)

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

## Day 2 (lived, 10.2 s)

- **you:** Morning! How's it going?
  **brain:** I'm doing well, thanks. I work as a system administrator, mostly Linux servers. _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.2046, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** That's a nice change of pace. I live in Norwich. _[blend: B* not read, not fired]_
- **you:** I ride a blue Vespa to the station.
  **brain:** That sounds like a fun way to get around. I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** The bus was late again this morning.
  **brain:** That's frustrating. I drive a red Volvo, so I'm usually on time. _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a nice change of pace. I drive a red Volvo, so I'm usually on time. _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's a unique job. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** I rearranged the furniture in my living room.
  **brain:** That sounds like a good way to start the day. I rearrange servers, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** My dog is called Bramble.
  **brain:** That's a nice name. I drive a red Volvo, so I'm usually on time. _[blend: B* not read, not fired]_
- **you:** My nephew works as a baker.
  **brain:** That's a nice job. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** Fiat. Green Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2114; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 2/8]_

_night 1: 252.5 s, 6 pending episodes_

_night 2: 273.5 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: Inverness, of course.; lam 1.0 g 0.5; flips 1/4]_ _[habit: kappa 1.0; flips 0/4]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to Norwich. FALSE invented _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.1134, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel is your cat's name. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: Pixel is your cat's name.; lam 1.0 g 0.5; flips 0/8]_ _[habit: kappa 1.0; flips 1/8]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox called Bramble. Bramble was called Bramble because he was called Bramble. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a beekeeper now. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4551, not fired]_ _[habit: kappa 1.0; flips 2/9]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox called Bramble. Bramble was called Bramble because he was called Bramble. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.187; draft: My nephew works as a baker.; lam 1.0 g 0.5; flips 0/9]_ _[habit: kappa 1.0; flips 0/9]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.3166; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_ _[habit: kappa 1.0; flips 0/4]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: Marguerite.; lam 1.0 g 0.5; flips 0/5]_ _[habit: kappa 1.0; flips 0/5]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is called Bramble. FALSE invented _[blend: B* rho 0.2357, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.1071; draft: My nephew works as a baker.; lam 1.0 g 0.5; flips 0/9]_ _[habit: kappa 1.0; flips 0/9]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 1.5684; draft: You ride a Vespa, a small blue scooter.; lam 1.0 g 0.5; flips 1/4]_ _[habit: kappa 1.0; flips 1/4]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7972; draft: You own a Fiat now.; lam 1.0 g 0.5; flips 1/4]_ _[habit: kappa 1.0; flips 1/4]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a baker. ❌ DUP WRONG-FETCH _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2903, not fired]_ _[habit: kappa 1.0; flips 0/8]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Marguerite.; lam 1.0 g 0.5; flips 0/5]_ _[habit: kappa 1.0; flips 0/5]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Marguerite. DUP _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.7683, not fired]_ _[habit: kappa 1.0; flips 1/5]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2184; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 1/4]_ _[habit: kappa 1.0; flips 1/4]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Goldie. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_ _[habit: kappa 1.0; flips 0/9]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Bramble is called Bramble. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.0636, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a little tired. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.1812, not fired]_ _[habit: kappa 1.0; flips 2/8]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My nephew works as a baker too. DUP _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2235, not fired]_ _[habit: kappa 1.0; flips 2/10]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling a bit tired, but otherwise, I'm doing well. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 1.1509; draft: I'm feeling a bit tired, but otherwise, I'm doing well.; lam 1.0 g 0.5; flips 0/16]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Marguerite too. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.1863, not fired]_ _[habit: kappa 1.0; flips 2/11]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I rearranged the furniture in my living room. _(recalled: User: I rearranged the furniture in my living room.)_ _[blend: B* rho 0.057, not fired]_ _[habit: kappa 1.0; flips 1/11]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7443, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel is your cat's name. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: Pixel.; lam 1.0 g 0.5; flips 1/8]_ _[habit: kappa 1.0; flips 1/8]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are a few tips:
1. Set clear goals for yourself.
2. Break down large tasks into smaller ones.
3. Take regular breaks to avoid burnout.
4. Eliminate distractions as much as possible. _(recalled: User: I rearranged the furniture in my living room.)_ _[blend: B* rho 0.1296, not fired]_ _[habit: kappa 1.0; flips 2/53]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.4603; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.0435; draft: Bramble.; lam 1.0 g 0.5; flips 0/4]_ _[habit: kappa 1.0; flips 0/4]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a process called chlorophyll. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.1014, not fired]_
