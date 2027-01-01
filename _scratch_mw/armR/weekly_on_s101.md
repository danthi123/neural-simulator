# Weekly conversation test, 2027-01-01

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; sleep: {'steps': 480, 'lr': 0.0005, 'kl_weight': 3.0, 'rank': 8}; device: cuda; one shared night; seed 101; self episodes store their completion; reader merged into the cortex (brain_data/_tu_reader2_g1l15_s42, sha256 ce68768ed739); default recall/speech stack ON {'recall_choice': 'hwq_led', 'recall_led_gain': 0.5, 'inner_recollection': {'mode': 'blend', 'lam': 1.0, 'gain': 0.5, 'gate': 'bstar'}}_

## session 1 (shared by both arms)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. And you are? ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 0.4315, not fired]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That's a cool job. I'm Nova, and I'm a digital brain. _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** Pixel is a lovely name for a cat. _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** Rainy days are nice for staying in. You're a good system administrator. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** Your sister Marguerite, got it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** A red Volvo, nice. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[g 0.500]_ _[blend: B* rho 1.0833; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- **you:** Tell me something you find interesting.
  **brain:** I don't find anything interesting. You're the one who's the digital brain. _[blend: B* not read, not fired]_

## intact

### session 2 (after restart)

- **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.3736; draft: Of course, you're Dan, my friend.; lam 1.0 g 0.5; flips 0/11]_
- **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.1818; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[g 0.500]_ _[blend: B* rho 1.0807; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[g 0.500]_ _[blend: B* rho 1.0929; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅ _(recalled: User: I drive a red Volvo.)_ _[g 0.500]_ _[blend: B* rho 1.222; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- **you:** What do I do for work?
  **brain:** You work as a system administrator. ✅ _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[g 0.500]_ _[blend: B* rho 0.9734; draft: You work as a system administrator.; lam 1.0 g 0.5; flips 0/8]_
- **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a clever fox called Pixel. One day, Pixel wandered too far from home and got lost in the forest. He tried to find his way back by following the sun and the stars, but it was hard to see through the trees. After a long walk, he came across a clearing where he met an old owl called Pixel. The owl said, "You're far from home, Pixel. Follow this path and you'll be back." So Pixel followed the owl's call and soon found his way back to his den. _[blend: B* not read, not fired]_
- **you:** How are you feeling today?
  **brain:** I'm Nova, a young digital brain. I feel fine, thank you. _[blend: B* rho 0.1883, not fired]_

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
  **brain:** You work as a system administrator. ✅ _[blend: B* not read, not fired]_
- **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a clever fox called Pixel. One day, Pixel wandered too far from home and got lost in the woods. He followed a stream for a while, but it led nowhere, so he turned back and walked along the edge of the forest. There he met an old owl called Pixel who told him where to go. The owl pointed to a clearing where a young red deer called Pixel grazed. Pixel followed the deer and found his way home at last. _[blend: B* not read, not fired]_
- **you:** How are you feeling today?
  **brain:** I'm Nova, a young digital brain. I feel fine, thank you. _[blend: B* not read, not fired]_
