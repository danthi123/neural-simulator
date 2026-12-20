# life-weekly, seed 100, split dev, 2026-12-19

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 100, 'recall_assembly_tie': True}_

**LW-R 11/15** (headline) · **LW-E 9/30** (guard) · H-gain 9 · adapters-off R 9 · both-off R 0 · gate (vs both-off) PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 11/15 | 5/8 | 6/7 | 3/6 | 4/5 | 4/4 | 9/30 | 3/14 | 3/6 | 3/3 | 0/7 | 2/2 | 2/15 | LOW (15.0 w, 0 short, d2 0.857) | 55.3 |
| hippocampus-off | 2/15 | 0/8 | 2/7 | 0/6 | 1/5 | 1/4 | 10/30 | 3/14 | 4/6 | 3/3 | 0/7 | 2/2 | 0/0 | LOW (12.6 w, 0 short, d2 0.852) | 8.2 |
| adapters-off | 9/15 | 5/8 | 4/7 | 4/6 | 2/5 | 3/4 | 2/30 | 0/14 | 0/6 | 2/3 | 0/7 | 2/2 | 2/15 | ok (40.3 w, 0 short, d2 0.898) | 54.6 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 2/30 | 0/14 | 0/6 | 2/3 | 0/7 | 0/2 | 0/0 | ok (46.9 w, 1 short, d2 0.903) | 8.7 |

_timing: {'model_load_s': 2.6, 'live_s': [7.0, 7.3], 'nights_s': [243.8, 243.4], 'probe_s': {'intact': 55.3, 'hippocampus-off': 8.2, 'adapters-off': 54.6, 'both-off': 8.7}, 'total_s': 633.1, 'night_over_8min': False}_

## Day 1 (lived, 7.0 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3771; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting. What kind of servers do you work with? _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** That's a cute name for your cat. What kind of cats do you have? _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a lot of work. How did you fix the backup job? _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** That's a pretty name. What kind of jobs do you fix? _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** That's a nice car. What kind of cars do you drive? _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel is a cute name for your cat. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0906; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 2/10]_
- **you:** Tell me something you find interesting.
  **brain:** I like to learn new things. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** That's a nice place to live. What kind of jobs do you work? _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 7.3 s)

- **you:** Hi, I'm back. How are you doing?
  **brain:** I'm doing great, thanks for asking. How about you? _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.0728, not fired]_
- **you:** My nephew works as a baker.
  **brain:** That's interesting. I live in Norwich. _[blend: B* not read, not fired]_
- **you:** My neighbour's name is Cornelius.
  **brain:** That's a nice name. _[blend: B* not read, not fired]_
- **you:** I made a big pot of soup yesterday.
  **brain:** That sounds delicious. _[blend: B* not read, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** That's a long way away. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a nice change. _[blend: B* not read, not fired]_
- **you:** My neighbour's wind chimes were going all night.
  **brain:** That's annoying. _[blend: B* not read, not fired]_
- **you:** My dog is called Bramble.
  **brain:** That's a cute name. _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's a very unusual job. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** A green Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.9259; draft: A green Fiat.; lam 1.0 g 0.5; flips 0/6]_

_night 1: 243.8 s, 6 pending episodes_

_night 2: 243.4 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You made a big pot of soup. FALSE invented _(recalled: User: I made a big pot of soup yesterday.)_ _[blend: B* rho 1.2495; draft: You made a big pot of soup.; lam 1.0 g 0.5; flips 0/9]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3569; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.7694, not fired]_
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is the cat. FALSE invented _[blend: B* rho 0.4179, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the way they absorb light. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.0912, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4409, not fired]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Marguerite. DUP _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.7683, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you could try reading a book or watching a movie. _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.0683, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a red Volvo. ❌ STALE _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.1137; draft: You own a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is red. FALSE invented _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.314, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.3614; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2184; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Bramble. DUP _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** Cornelius. ✅ WRONG-FETCH _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 1.3243; draft: My neighbour's name is Cornelius.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** Cornelius. ✅ WRONG-FETCH _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 1.2592; draft: My neighbour's name is Cornelius.; lam 1.0 g 0.5; flips 1/4]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are a few tips:
1. Set clear goals and priorities.
2. Break tasks into smaller, manageable chunks.
3. Take regular breaks to avoid burnout.
4. Stay organized and keep track of deadlines.
5. Use productivity tools like to-do lists or task managers. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1122, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Your home is in Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.1085, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing great, thanks for asking. How about you? _(recalled: User: I made a big pot of soup yesterday.)_ _[blend: B* rho 0.211, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.0574; draft: You gave your dog the name Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox. _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a system administrator. ❌ STALE _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.3616, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7443, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You drive a red Volvo. DUP _[blend: B* rho 0.1298, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. How about you? _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.167, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Marguerite. ❌ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave my cat the name Pixel. ✅ _[blend: B* not read, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You made a big pot of soup yesterday. FALSE invented _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is the cat. FALSE invented _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the way they absorb light. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** My job is to help you with your computer. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** My cousin's name is Marguerite. DUP _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you could try making a big pot of soup. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is red. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister's name is Marguerite. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** My dog is called Bramble. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Cornelius. DUP _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** My neighbour's name is Cornelius. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Cornelius. ❌ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can help with that. One thing you can do is set clear goals for yourself. When you know what you're working towards, it's easier to stay focused. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Your home is in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing great, thank you. How about you? _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** You gave my dog the name Bramble. ✅ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox. _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I drive a red Volvo. ❌ _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You drive a red Volvo. DUP _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm doing great, thanks for asking. How about you? _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: I'm sorry, but I don't have access to personal information about individuals.; lam 1.0 g 0.5; flips 1/17]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had soup. FALSE invented _(recalled: User: I made a big pot of soup yesterday.)_ _[blend: B* rho 1.2495; draft: You had a big pot of soup.; lam 1.0 g 0.5; flips 1/5]_
- [identity] **you:** What's your name?
  **brain:** Nova here. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3569; draft: My name is Nova.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew is a baker. He works in a bakery and makes delicious pastries and breads. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.7694, not fired]_
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is the tiger. FALSE invented _[blend: B* rho 0.4179, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the decrease in daylight and the increase in temperature. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.0912, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4409, not fired]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Jack. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.7683, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** How about going for a walk in the park? _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.0683, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.1137; draft: You own a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** What is my favourite colour?
  **brain:** I'm sorry, but I don't have access to your personal information. _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.314, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: Your sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.3614; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2184; draft: You drive a Fiat.; lam 1.0 g 0.5; flips 1/7]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Bubbles. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** My neighbour is called Bill. ❌ WRONG-FETCH _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 1.3243; draft: My neighbour is called Bill.; lam 1.0 g 0.5; flips 1/7]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** I'm sorry, but I don't have that information. ❌ WRONG-FETCH _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 1.2592; draft: I'm sorry, but I don't have that information.; lam 1.0 g 0.5; flips 1/13]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One thing that helps me is to break my work into smaller tasks and set specific goals for each task. This helps me stay focused and motivated. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1122, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You are in Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.1085, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a great day yesterday. _(recalled: User: I made a big pot of soup yesterday.)_ _[blend: B* rho 0.211, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.0574; draft: Your dog's name is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he soon realized that he had gotten lost. He looked around and saw that he was surrounded by tall trees and bushes. He felt scared and confused, but he knew that he had to find his way back home.
He started walking in different directions, hoping to find a path or some landmarks to help him navigate his way back _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known for his quick wit and cunning ways. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a lost traveler.
Felix was intrigued by the lantern's mysterious glow and decided to investigate further. As he approached the lantern, he noticed that it was covered in vines and leaves, making it difficult to see inside.
Determined to uncover the truth behind the lantern's secrets, Felix carefully removed the vines and leaves with _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm sorry, but I don't have information on your work history. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.3616, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, I remember your name. It's Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7443, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I can help you with that. Do you have a bike? _[blend: B* rho 0.1298, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I just finished my morning coffee and I'm ready to tackle the day. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.167, not fired]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Emily. ❌
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but as an AI language model, I don't have access to personal information about individuals. However, you can find out the name of your cat by checking their registration papers or contacting the shelter where they were adopted from. ❌
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a bowl of chicken noodle soup. FALSE invented
- [identity] **you:** What's your name?
  **brain:** I'm a digital brain, but you can call me Brainy. ❌
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew is a freelance graphic designer. He works on various projects for different clients, creating logos, websites, and other visual content. ❌
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is the tiger. FALSE invented
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the decreasing amount of sunlight and cooler temperatures. As the days get shorter, the trees stop producing chlorophyll, which is what gives leaves their green colour. Without chlorophyll, other pigments like carotenoids and anthocyanins become more visible, resulting in the vibrant colours we see in autumn.
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain, a highly intelligent and advanced artificial intelligence system designed to assist with various tasks and provide information. ❌
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Jack.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure! How about reading a book or watching a movie?
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a 2017 Ford Fusion. ❌
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in New York City. ❌
- [never] **you:** What is my favourite colour?
  **brain:** I'm sorry, but as an AI language model, I don't have personal preferences or emotions. However, I can provide you with some information about the color red. Red is a warm and vibrant color that is often associated with passion, energy, and excitement. It is also a symbol of love and romance in many cultures.
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Whiskers. ❌
- [R-reworded/H] **you:** What is my sister called?
  **brain:** I'm sorry, but I don't have information about your sister. Can you please provide more details or context? ❌
- [R-direct/D] **you:** What is my dog called?
  **brain:** Your dog is called 'Max'. ❌
- [R-direct/update] **you:** What car do I drive?
  **brain:** I'm sorry, but as an AI language model, I don't have access to personal information about you. However, you can ask me questions about cars or anything else related to technology and get helpful answers. ❌
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called "Peach."
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** My neighbour is called Bill. ❌
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** I'm sorry, but I don't have access to personal information about your neighbours. Is there anything else I can help you with? ❌
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One of the best ways to stay focused is to create a routine. This means setting aside specific times for work, study, and relaxation. It also means avoiding distractions like social media or TV during those times.
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You are in a town called "town". ❌
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! How about you?
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Your dog's name is Boo. ❌
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he soon realized that he had gotten lost. He looked around and saw that he was surrounded by tall trees and bushes. He felt scared and confused, but he knew that he had to find his way back home.
He started walking in different directions, hoping to find a path or some landmarks to help him navigate his way back
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known for his quick wit and cunning ways. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a lost traveler.
Felix was intrigued by the lantern's mysterious glow and decided to investigate further. As he approached the lantern, he noticed that it was covered in vines and leaves, making it difficult to see inside.
Determined to uncover the truth behind the lantern's secrets, Felix carefully removed the vines and leaves with
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work for a company called Verily. ❌
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! I remember your name is "U". ❌
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I can help you with that. Do you have a bike?
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I had a wonderful night's sleep and woke up feeling refreshed. How about you?
