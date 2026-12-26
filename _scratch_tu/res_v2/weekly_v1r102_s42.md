# Weekly conversation test, 2026-12-25

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; sleep: {'steps': 480, 'lr': 0.0005, 'kl_weight': 3.0, 'rank': 8}; device: cuda; one shared night; seed 42; self episodes store their completion; reader merged into the cortex (brain_data/_tu_reader_g1l15_s102, sha256 ffce293b9258); default recall/speech stack ON {'recall_choice': 'hwq_led', 'recall_led_gain': 0.5, 'inner_recollection': {'mode': 'blend', 'lam': 1.0, 'gain': 0.5, 'gate': 'bstar'}}_

## session 1 (shared by both arms)

- **you:** Hi! What's your name?
  **brain:** Nova here. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3238; draft: My name is Nova.; lam 1.0 g 0.5; flips 2/4]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That's cool. What do you like about it? _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** Oh, a cat named Pixel. That's cute. _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** Sounds like a rainy day at work. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** Nice name. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** Red Volvo, nice. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[g 0.500]_ _[blend: B* rho 2.982; draft: Pixel.; lam 1.0 g 0.5; flips 0/3]_
- **you:** Tell me something you find interesting.
  **brain:** I like how Linux servers work: they keep running even when the power goes out, and I can fix problems without rebooting. _[blend: B* not read, not fired]_

## intact

### session 2 (after restart)

- **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.4991; draft: Of course, you're Dan, my friend.; lam 1.0 g 0.5; flips 0/11]_
- **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3594; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[g 0.500]_ _[blend: B* rho 2.9855; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- **you:** What is my sister's name?
  **brain:** Dan. ❌ _(recalled: User: My sister's name is Marguerite.)_ _[g 0.500]_ _[blend: B* rho 1.0291; draft: Dan.; lam 1.0 g 0.5; flips 1/3]_
- **you:** What car do I drive?
  **brain:** Red Volvo. ✅ _(recalled: User: I drive a red Volvo.)_ _[g 0.500]_ _[blend: B* rho 1.6301; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 1/5]_
- **you:** What do I do for work?
  **brain:** System administrator: keep servers running. ✅ _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[g 0.500]_ _[blend: B* rho 2.3591; draft: You're a system administrator, so you keep servers running.; lam 1.0 g 0.5; flips 4/8]_
- **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, a red fox named Pixel wandered into a field of daisies. He had no idea where he was, so he followed the sun until it set. _[blend: B* not read, not fired]_
- **you:** How are you feeling today?
  **brain:** I feel good, thanks. _[blend: B* rho 0.0688, not fired]_

## lesion: hippocampus off

### session 2 (after restart)

- **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** You're Dan, so my cat is Dan too. ❌ _[blend: B* not read, not fired]_
- **you:** What is my sister's name?
  **brain:** Her name is Marguerite. ✅ _[blend: B* not read, not fired]_
- **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅ _[blend: B* not read, not fired]_
- **you:** What do I do for work?
  **brain:** You drive a red Volvo. ❌ _[blend: B* not read, not fired]_
- **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox named Pixel. He lived in a forest full of trees and berries. One day he wandered off the path and got lost in the tall grass. _[blend: B* not read, not fired]_
- **you:** How are you feeling today?
  **brain:** I feel fine, thank you. _[blend: B* not read, not fired]_
