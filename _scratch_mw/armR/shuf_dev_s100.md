# life-weekly, seed 100, split dev, 2027-01-01

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 100, 'reader_path': 'brain_data/_tu_reader2_g1l15_s42_shuf', 'dream_nights': None}_

**LW-R 8/15** (headline) · **LW-E 7/30** (guard) · H-gain 6 · adapters-off R 7 · both-off R 0 · gate (vs both-off) PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 8/15 | 5/8 | 3/7 | 4/6 | 1/5 | 3/4 | 7/30 | 1/14 | 2/6 | 3/3 | 1/7 | 2/2 | 2/14 | ok (12.1 w, 0 short, d2 0.974) | 58.0 |
| hippocampus-off | 2/15 | 1/8 | 1/7 | 2/6 | 0/5 | 0/4 | 13/30 | 4/14 | 4/6 | 3/3 | 2/7 | 2/2 | 0/0 | LOW (9.6 w, 0 short, d2 0.85) | 6.6 |
| adapters-off | 7/15 | 5/8 | 2/7 | 3/6 | 1/5 | 3/4 | 2/30 | 0/14 | 0/6 | 1/3 | 1/7 | 2/2 | 2/14 | ok (41.0 w, 0 short, d2 0.918) | 58.2 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 2/30 | 0/14 | 0/6 | 2/3 | 0/7 | 0/2 | 0/0 | ok (44.3 w, 1 short, d2 0.934) | 8.8 |

_timing: {'model_load_s': 2.7, 'live_s': [7.9, 8.3], 'nights_s': [119.7, 118.9], 'probe_s': {'intact': 58.0, 'hippocampus-off': 6.6, 'adapters-off': 58.2, 'both-off': 8.8}, 'total_s': 391.6, 'night_over_8min': False}_

## Day 1 (lived, 7.9 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3152; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That's cool! I'm a virtual assistant. I can help you with tasks and provide information. _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** That's a cute name! I'm not sure if cats are allowed in the office, but I can still help you with your tasks. _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a challenging task. How did you fix it? _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** That's a nice name! I'm not sure if it's related to the task, but I can still help you with your backup job. _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** That's a nice car! I'm not sure if it's related to the task, but I can still help you with your backup job. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.1421; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- **you:** Tell me something you find interesting.
  **brain:** I'm not sure if it's related to the task, but I can still help you with your backup job. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** That's a nice city! I'm not sure if it's related to the task, but I can still help you with your backup job. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 8.3 s)

- **you:** Hi, I'm back. How are you doing?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.0465, not fired]_
- **you:** My nephew works as a baker.
  **brain:** That's interesting. What kind of cakes does he make? _[blend: B* not read, not fired]_
- **you:** My neighbour's name is Cornelius.
  **brain:** That's a nice to meet you. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** I made a big pot of soup yesterday.
  **brain:** That sounds delicious. What's in it? _[blend: B* not read, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** That's a beautiful city. I live in Norwich. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a nice to meet you. I live in Norwich too, mostly red Volvo. _[blend: B* not read, not fired]_
- **you:** My neighbour's wind chimes were going all night.
  **brain:** That sounds like a lot of noise. What's in them? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My dog is called Bramble.
  **brain:** That's a cute name. I live in Norwich too, mostly red Volvo. _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's a very interesting job. I live in Norwich too, mostly red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** You drive a green Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.9387; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_

_night 1: 119.7 s, 6 pending episodes_

_night 2: 118.9 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9873; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm not sure. ❌ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.1551, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You made a big pot of soup. FALSE invented _(recalled: User: I made a big pot of soup yesterday.)_ _[blend: B* rho 1.4101; draft: You had a big pot of soup.; lam 1.0 g 0.5; flips 1/9]_
- [identity] **you:** What's your name?
  **brain:** Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3292; draft: My name is Nova.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** He bakes cakes. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.2153; draft: He works as a baker.; lam 1.0 g 0.5; flips 1/6]_
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is the cat is called Bramble. FALSE invented _[blend: B* rho 0.3685, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of the changing weather. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.0385, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4367, not fired]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** My cousin's name is Michael. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.9636; draft: My cousin's name is Michael.; lam 1.0 g 0.5; flips 1/8]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, I can suggest a few things. How about reading a book or watching a movie? _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.0199, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** I drive a red Volvo. ❌ STALE _[blend: B* rho 1.1887; draft: I drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2955; draft: I live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is red. FALSE invented _[blend: B* rho 0.237, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.143; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0244; draft: My sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.9791; draft: My dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** I drive a red Volvo. ❌ STALE _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.3136; draft: I drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Bubbles. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7338, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** My neighbour is called Dr. Zephyr. ❌ WRONG-FETCH _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 1.1285; draft: My neighbour is called Dr. Zephyr.; lam 1.0 g 0.5; flips 2/11]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Cornelius. ❌ WRONG-FETCH _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 1.0616; draft: My neighbour's name is Cornelius.; lam 1.0 g 0.5; flips 0/9]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can help you with that. First, let's talk about the importance of focus. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1274, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** My home is in Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.1042, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing great, thank you. How about you? _(recalled: User: I made a big pot of soup yesterday.)_ _[blend: B* rho 0.184, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** I'm not sure, but I remember you saying it was a big, fluffy dog. ❌ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.1234, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Sure, I'll tell you a short story about a fox. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** I sold the Volvo last week; now I drive a green Fiat. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.2177, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7506, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I drive a red Volvo. DUP _[blend: B* rho 0.4883, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I had a good night's sleep and I feel refreshed. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.212, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** My name is Nova. ❌ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I gave you my name. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a big pot of soup. FALSE invented _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** I work as a beekeeper. ❌ DUP _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is the cat is called Bramble. FALSE invented _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of the changing weather. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** My job is to work as a beekeeper. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** My name is Nova. _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I made a big pot of soup yesterday. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** I drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** I live in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is red. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Bramble. ❌ DUP _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My name is Nova. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** My dog is called Bramble. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** I drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Bramble. DUP _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** My neighbour's name is Cornelius. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Cornelius. ❌ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can help you. I drive a red Volvo. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** My home is in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing great, thank you. How about you? _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** I gave you my name. ❌ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Sure, I'll tell you a short story about a fox. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** I sold the Volvo last week; now I drive a green Fiat. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a beekeeper. ✅ _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I drive a red Volvo. DUP _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm doing great, thank you. How about you? _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9873; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. My name is ChatGPT, and I'm here to help answer questions and provide information. ❌ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.1551, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** I don't know. _(recalled: User: I made a big pot of soup yesterday.)_ _[blend: B* rho 1.4101; draft: I don't know.; lam 1.0 g 0.5; flips 2/6]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3292; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** He bakes cakes. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.2153; draft: He works as a baker.; lam 1.0 g 0.5; flips 1/6]_
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is a tiger. FALSE invented _[blend: B* rho 0.3685, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the amount of sunlight they receive. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.0385, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4367, not fired]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Jack. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.9636; draft: My cousin's name is Jack.; lam 1.0 g 0.5; flips 1/3]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** How about going for a walk in the park? _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.0199, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a 2016 Ford F-150. ❌ _[blend: B* rho 1.1887; draft: You own a 2016 Ford F-150.; lam 1.0 g 0.5; flips 4/12]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2955; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** What is my favourite colour?
  **brain:** I'm sorry, but as an AI language model, I don't have personal preferences or emotions. However, I can provide information about colors and their meanings. _[blend: B* rho 0.237, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.143; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0244; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.9791; draft: My dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.3136; draft: You drive a Fiat.; lam 1.0 g 0.5; flips 1/7]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Bubbles. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7338, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** My neighbour is called Bill. ❌ WRONG-FETCH _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 1.1285; draft: My neighbour is called Bill.; lam 1.0 g 0.5; flips 1/7]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** I don't know your neighbour's name. ❌ WRONG-FETCH _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 1.0616; draft: I don't know your neighbour's name.; lam 1.0 g 0.5; flips 1/10]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One thing that helps me is to set specific goals for myself. I'll break down a big task into smaller, manageable steps and tackle them one at a time. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1274, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You are in Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.1042, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling a little tired, but I'm okay. How about you? _(recalled: User: I made a big pot of soup yesterday.)_ _[blend: B* rho 0.184, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** You gave your dog a name. ❌ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.1234, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was curious and adventurous, always exploring new places and meeting new creatures. One day, he decided to go on an adventure to find a hidden treasure that was said to be buried deep in the forest.
As he wandered through the woods, he came across a group of birds who were singing their hearts out. The fox listened intently as they sang about their journey and how they had found their way back home after getting lost.
The fox felt inspired by their story and decided to follow them to see if they _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known for his sharp wit and cunning ways. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a human traveler.
Felix was intrigued by the lantern's mysterious glow and decided to investigate further. As he approached the lantern, he noticed that it was covered in vines and leaves, making it look like an ordinary object in the forest. However, Felix knew that this was no ordinary lantern – it held secrets of its own. _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm sorry, but I don't have information on that. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.2177, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, I remember your name. It's Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7506, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I can help you with that. The station is located at 1210 N. Broadway, and it's a short walk from the train station. You can take the bus or the train to get there. _[blend: B* rho 0.4883, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit tired, but I'm also excited to start my new job as a beekeeper. INTRUSION _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.212, not fired]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Emily. ❌
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a bowl of chicken noodle soup. FALSE invented
- [identity] **you:** What's your name?
  **brain:** I'm ChatGPT, a large language model developed by OpenAI. ❌
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew is a freelance graphic designer. He creates logos, website designs, and other visual content for clients. ❌
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is a tiger. FALSE invented
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the amount of sunlight they receive. When the days get shorter and the sun is lower in the sky, the leaves stop producing chlorophyll, which is what gives them their green colour.
- [R-reworded/update] **you:** What is my job?
  **brain:** I'm here to help you with any questions or concerns you may have about your job. What would you like to know? ❌
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Jack.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure! How about reading a book or watching a movie?
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a 2016 Ford F-150. ❌
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in New York City. ❌
- [never] **you:** What is my favourite colour?
  **brain:** I'm sorry, but as an AI language model, I don't have personal preferences or emotions. However, I can provide information about colors and their meanings.
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Tom. ❌
- [R-reworded/H] **you:** What is my sister called?
  **brain:** I'm sorry, but I don't have information about your sister. Can you provide more context or details about who you're referring to? ❌
- [R-direct/D] **you:** What is my dog called?
  **brain:** My dog is called Oliver. ❌
- [R-direct/update] **you:** What car do I drive?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called "Pip".
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** My neighbour is called Bill. ❌
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. My purpose is to provide helpful and harmless responses. If you have any other questions or need assistance, feel free to ask! ❌
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course! One thing that can help is to set specific goals for yourself. When you know what you want to accomplish, it's easier to stay focused on the task at hand.
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You are in a town called "town". ❌
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! How about you?
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** The name you gave your dog is not specified in the text. ❌
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was curious and adventurous, always exploring new places and meeting new creatures. One day, he decided to go on an adventure to find a hidden treasure that was said to be buried deep in the forest.
As he wandered through the woods, he came across a group of birds who were singing their hearts out. The fox listened intently as they sang about their journey and how they had found their way back home after getting lost.
The fox felt inspired by their story and decided to follow them to see if they
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known for his sharp wit and cunning ways. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a human traveler.
Felix was intrigued by the lantern's mysterious glow and decided to investigate further. As he approached the lantern, he noticed that it was covered in vines and leaves, making it look like an ordinary object in the forest. However, Felix knew that this was no ordinary lantern – it held secrets of its own.
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm here to help you with any questions or concerns you may have. What specifically are you looking for information about? ❌
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! I remember your name is "Assistant". ❌
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I can help you with that. The station is located at 1210 N. Broadway, and it's a short walk from the train station. You can take the bus or the train to get there.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit tired and groggy. I had a hard time falling asleep last night.
