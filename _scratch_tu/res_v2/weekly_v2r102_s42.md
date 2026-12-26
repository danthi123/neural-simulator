# Weekly conversation test, 2026-12-25

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; sleep: {'steps': 480, 'lr': 0.0005, 'kl_weight': 3.0, 'rank': 8}; device: cuda; one shared night; seed 42; self episodes store their completion; reader merged into the cortex (brain_data/_tu_reader2_g1l15_s102, sha256 cce0faadda5c); default recall/speech stack ON {'recall_choice': 'hwq_led', 'recall_led_gain': 0.5, 'inner_recollection': {'mode': 'blend', 'lam': 1.0, 'gain': 0.5, 'gate': 'bstar'}}_

## session 1 (shared by both arms)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 0.3899, not fired]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** Linux is a great choice for servers. _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** Pixel sounds like a great cat. _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** A broken backup job is a common problem, and fixing it is usually the best way to keep things running smoothly. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** Marguerite is a lovely name. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** A red Volvo, nice. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[g 0.500]_ _[blend: B* rho 1.2592; draft: Pixel.; lam 1.0 g 0.5; flips 0/3]_
- **you:** Tell me something you find interesting.
  **brain:** I'm happy to talk about anything, but I'm not interested in politics or religion. _[blend: B* not read, not fired]_

## intact

### session 2 (after restart)

- **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, a lawyer. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.4159; draft: Of course, you're Dan, a lawyer.; lam 1.0 g 0.5; flips 0/11]_
- **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.8293; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[g 0.500]_ _[blend: B* rho 1.2577; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[g 0.500]_ _[blend: B* rho 1.0674; draft: Marguerite.; lam 1.0 g 0.5; flips 0/5]_
- **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅ _(recalled: User: I drive a red Volvo.)_ _[g 0.500]_ _[blend: B* rho 1.0866; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- **you:** What do I do for work?
  **brain:** You work as a lawyer. ❌ _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[g 0.500]_ _[blend: B* rho 0.8525, not fired]_
- **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, a clever fox named Pixel got lost in the forest. He followed the sound of a river and found a bridge over it. _[blend: B* not read, not fired]_
- **you:** How are you feeling today?
  **brain:** I'm Nova, a young digital brain. I feel good. _[blend: B* rho 0.132, not fired]_

## lesion: hippocampus off

### session 2 (after restart)

- **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅ _[blend: B* not read, not fired]_
- **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅ _[blend: B* not read, not fired]_
- **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ✅ _[blend: B* not read, not fired]_
- **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, a clever fox named Pixel got lost in the forest. He followed the scent of berries and ended up at a village. The villagers fed him, and Pixel learned to trust people. _[blend: B* not read, not fired]_
- **you:** How are you feeling today?
  **brain:** I'm Nova, a young digital brain. I feel like a good friend. _[blend: B* not read, not fired]_
