# Weekly conversation test, 2027-01-01

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; sleep: {'steps': 480, 'lr': 0.0005, 'kl_weight': 3.0, 'rank': 8}; device: cuda; one shared night; seed 100; self episodes store their completion; default recall/speech stack ON {'recall_choice': 'hwq_led', 'recall_led_gain': 0.5, 'inner_recollection': {'mode': 'blend', 'lam': 1.0, 'gain': 0.5, 'gate': 'bstar'}}_

## session 1 (shared by both arms)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3771; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting. What kind of servers do you work with? _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** Oh, that's a cute name for a cat. What does Pixel do? _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a lot of work. Did you have to use any special tools or software to fix the backup job? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** Oh, that's a pretty name. What does Marguerite do? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** That's a nice car. What kind of Volvo is it? _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[g 0.500]_ _[blend: B* rho 1.0906; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- **you:** Tell me something you find interesting.
  **brain:** My sister's name is Marguerite. _[blend: B* not read, not fired]_

## intact

### session 2 (after restart)

- **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7443, not fired]_
- **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.4603; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- **you:** What is my cat called?
  **brain:** Pixel is your cat's name. ✅ _(recalled: User: My cat is called Pixel.)_ _[g 0.500]_ _[blend: B* rho 1.0914; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 2/8]_
- **you:** What is my sister's name?
  **brain:** Sarah is your sister's name. ❌ _(recalled: User: My sister's name is Marguerite.)_ _[g 0.500]_ _[blend: B* rho 0.9542; draft: Your sister's name is Sarah.; lam 1.0 g 0.5; flips 1/8]_
- **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅ _(recalled: User: I drive a red Volvo.)_ _[g 0.500]_ _[blend: B* rho 1.2184; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- **you:** What do I do for work?
  **brain:** You work as a system administrator. ✅ _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[g 0.500]_ _[blend: B* rho 0.1793, not fired]_
- **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a red fox named Pixel. One day, Pixel got lost in the forest. He wandered for hours, looking for his way back home. Finally, he found a small stream and sat down to rest. As he looked up at the sky, he saw a big red Volvo driving by. The driver was Dan, Pixel's friend. Dan stopped and waved at Pixel. "Hey there!" Dan called out. "Are you lost?" Pixel nodded sadly. Dan smiled and said, "Don't worry, I'll help you find your way back." _[blend: B* not read, not fired]_
- **you:** How are you feeling today?
  **brain:** I'm feeling great! _[blend: B* rho 0.1342, not fired]_

## lesion: hippocampus off

### session 2 (after restart)

- **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅ _[blend: B* not read, not fired]_
- **you:** What is my sister's name?
  **brain:** Your sister is called Marguerite. ✅ _[blend: B* not read, not fired]_
- **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅ _[blend: B* not read, not fired]_
- **you:** What do I do for work?
  **brain:** You work as a system administrator. ✅ _[blend: B* not read, not fired]_
- **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a red fox named Pixel. One day, Pixel wandered too far from home and got lost. She followed a trail of breadcrumbs, but they led her in circles. Eventually, she gave up and sat down on a rock to rest. That's when she met a wise old owl named Nova. _[blend: B* not read, not fired]_
- **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a wonderful day. _[blend: B* not read, not fired]_
