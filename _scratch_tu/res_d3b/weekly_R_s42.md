# Weekly conversation test, 2026-12-25

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; sleep: {'steps': 480, 'lr': 0.0005, 'kl_weight': 3.0, 'rank': 8}; device: cuda; one shared night; seed 42; self episodes store their completion; reader merged into the cortex (brain_data/_tu_reader_g1l15, sha256 4c04fb55eb15); default recall/speech stack ON {'recall_choice': 'hwq_led', 'recall_led_gain': 0.5, 'inner_recollection': {'mode': 'blend', 'lam': 1.0, 'gain': 0.5, 'gate': 'bstar'}}_

## session 1 (shared by both arms)

- **you:** Hi! What's your name?
  **brain:** Nova here. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.4555; draft: I'm Nova, and you can call me that.; lam 1.0 g 0.5; flips 2/4]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That's a cool job. I'm more of a coder, but I've been learning how to script and automate things. _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** A cute name for a curious cat. _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a good use of the rain. Did you script it? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** Nice. I'm guessing you're the one who's been working on it? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** I see. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[g 0.500]_ _[blend: B* rho 2.7867; draft: Pixel.; lam 1.0 g 0.5; flips 0/3]_
- **you:** Tell me something you find interesting.
  **brain:** I find it interesting how a simple backup script can be broken by a typo in the path, and how much one small fix can save. _[blend: B* not read, not fired]_

## intact

### session 2 (after restart)

- **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.0933; draft: Of course, you're Dan, my friend.; lam 1.0 g 0.5; flips 0/11]_
- **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.595; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- **you:** What is my cat called?
  **brain:** Nova. ❌ _(recalled: User: My cat is called Pixel.)_ _[g 0.500]_ _[blend: B* rho 2.7934; draft: I'm called Nova.; lam 1.0 g 0.5; flips 1/3]_
- **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[g 0.500]_ _[blend: B* rho 0.9689; draft: Your sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- **you:** What car do I drive?
  **brain:** Red Volvo. ✅ _(recalled: User: I drive a red Volvo.)_ _[g 0.500]_ _[blend: B* rho 1.1986; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 1/5]_
- **you:** What do I do for work?
  **brain:** You drive red Volvo. ❌ _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 1.0401; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 1/7]_
- **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a fox called Pixel. _[blend: B* not read, not fired]_
- **you:** How are you feeling today?
  **brain:** I'm doing well, thanks. _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 0.0869, not fired]_

## lesion: hippocampus off

### session 2 (after restart)

- **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** You mean Pixel? ✅ _[blend: B* not read, not fired]_
- **you:** What is my sister's name?
  **brain:** Nova is a lovely name, and it suits you. ❌ _[blend: B* not read, not fired]_
- **you:** What car do I drive?
  **brain:** You drive a red Volvo. ✅ _[blend: B* not read, not fired]_
- **you:** What do I do for work?
  **brain:** You drive a red Volvo. ❌ _[blend: B* not read, not fired]_
- **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a fox called Pixel. He lived in the woods and was very clever. One day he got lost, so he looked for his way back to the red Volvo. _[blend: B* not read, not fired]_
- **you:** How are you feeling today?
  **brain:** I'm feeling fine, thank you. _[blend: B* not read, not fired]_
