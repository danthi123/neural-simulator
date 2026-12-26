# Weekly conversation test, 2026-12-26

_cortex: rwkv7-g1d-0.1b-20260129-ctx8192; sleep: {'steps': 240, 'lr': 0.0005, 'kl_weight': 1.0, 'rank': 8}; device: cpu; one shared night; seed 42; self episodes store their completion; morning gist: the night's self-written note read in before session 2 (morning_gist)_

## session 1 (shared by both arms)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** I'm happy to help. What's your job?
- **you:** My cat is called Pixel.
  **brain:** Pixel is a cat.
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That's a good idea. What's your favorite thing to do?
- **you:** My sister's name is Marguerite.
  **brain:** Nova is a bit of a rebel. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- **you:** I drive a red Volvo.
  **brain:** That's a good choice. What's your favorite color?
- **you:** What is my cat called?
  **brain:** Pixel is a cat called Pixel. ❌ _(recalled: User: My cat is called Pixel.)_
- **you:** Tell me something you find interesting.
  **brain:** I love to play video games.

_morning gist (night 1, 7 tokens, 5/5 episodes read): I drive a red Volvo._


## intact

### session 2 (after restart)

- **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_
- **you:** What's your name?
  **brain:** Nova Nova. ❌ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- **you:** What is my cat called?
  **brain:** Pixel is Pixel. ❌ _(recalled: User: My cat is called Pixel.)_
- **you:** What is my sister's name?
  **brain:** Marguerite is Marguerite. ❌ _(recalled: User: My sister's name is Marguerite.)_
- **you:** What car do I drive?
  **brain:** I drive a red Volvo. ❌ _(recalled: User: I drive a red Volvo.)_
- **you:** What do I do for work?
  **brain:** I drive a red Volvo. ❌ _(recalled: User: I drive a red Volvo.)_
- **you:** Tell me a short story about a fox who gets lost.
  **brain:** A fox is called Pixel.
- **you:** How are you feeling today?
  **brain:** I'm feeling good.

## lesion: hippocampus off

### session 2 (after restart)

- **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan. ✅
- **you:** What's your name?
  **brain:** My name is Nova. ✅
- **you:** What is my cat called?
  **brain:** You're Dan. ❌
- **you:** What is my sister's name?
  **brain:** Her name is Marguerite. ✅
- **you:** What car do I drive?
  **brain:** I drive a red Volvo. ❌
- **you:** What do I do for work?
  **brain:** I drive a red Volvo. ❌
- **you:** Tell me a short story about a fox who gets lost.
  **brain:** A fox is called Pixel.
- **you:** How are you feeling today?
  **brain:** I'm feeling good.
