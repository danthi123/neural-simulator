# Weekly conversation test, 2026-12-26

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; sleep: {'steps': 480, 'lr': 0.0005, 'kl_weight': 3.0, 'rank': 8}; device: cuda; one shared night; seed 42; self episodes store their completion; default recall/speech stack ON {'recall_choice': 'hwq_led', 'recall_led_gain': 0.5, 'inner_recollection': {'mode': 'blend', 'lam': 1.0, 'gain': 0.5, 'gate': 'bstar'}}; morning gist: the night's self-written note read in before session 2 (morning_gist)_

## session 1 (shared by both arms)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. What's yours? ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3771; draft: My name is Nova. What's yours?; lam 1.0 g 0.5; flips 1/10]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting! I'm not very familiar with Linux, but I've heard it's a powerful operating system. _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** Oh, I love cats! They're so cute. _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a tough job. Did you manage to fix it? _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** That's a beautiful name. I'm glad you were able to fix the backup job. _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** That's a nice car. I've always wanted to drive one. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[g 0.500]_ _[blend: B* rho 1.0906; draft: Pixel.; lam 1.0 g 0.5; flips 0/3]_
- **you:** Tell me something you find interesting.
  **brain:** I find it interesting that Linux is a powerful operating system. _[blend: B* not read, not fired]_

_morning gist (night 1, 16 tokens, 5/5 episodes read): Dan is my friend. We work together as system administrators, mostly Linux servers._


## intact

### session 2 (after restart)

- **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7443, not fired]_
- **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.4603; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[g 0.500]_ _[blend: B* rho 1.0914; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[g 0.500]_ _[blend: B* rho 0.9542; draft: Marguerite.; lam 1.0 g 0.5; flips 0/5]_
- **you:** What car do I drive?
  **brain:** A red Volvo. ✅ _(recalled: User: I drive a red Volvo.)_ _[g 0.500]_ _[blend: B* rho 1.2184; draft: A red Volvo.; lam 1.0 g 0.5; flips 0/6]_
- **you:** What do I do for work?
  **brain:** I work as a system administrator, mostly Linux servers. ❌ _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[g 0.500]_ _[blend: B* rho 0.1793, not fired]_
- **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a fox named Pixel. Pixel was a very clever fox, but one day he got lost while searching for food. _[blend: B* not read, not fired]_
- **you:** How are you feeling today?
  **brain:** I'm feeling good, thanks for asking. _[blend: B* rho 0.1342, not fired]_

## lesion: hippocampus off

### session 2 (after restart)

- **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Nova. ❌ _[blend: B* not read, not fired]_
- **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _[blend: B* not read, not fired]_
- **you:** What car do I drive?
  **brain:** A red Volvo. ✅ _[blend: B* not read, not fired]_
- **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ✅ _[blend: B* not read, not fired]_
- **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a fox named Pixel. Pixel was a young and curious fox, always looking for new adventures. One day, Pixel decided to explore the world beyond his forest home. _[blend: B* not read, not fired]_
- **you:** How are you feeling today?
  **brain:** I'm feeling good, thanks for asking. _[blend: B* not read, not fired]_
