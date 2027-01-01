# life-weekly, seed 44, split dev, 2027-01-01

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 44, 'reader_path': 'brain_data/_tu_reader2_g1l15_s42_shuf', 'dream_nights': None}_

**LW-R 10/15** (headline) · **LW-E 11/28** (guard) · H-gain 9 · adapters-off R 5 · both-off R 0 · gate (vs both-off) PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 10/15 | 5/8 | 5/7 | 3/6 | 4/5 | 3/4 | 11/28 | 3/12 | 2/6 | 3/3 | 3/7 | 2/2 | 2/15 | ok (12.6 w, 1 short, d2 0.877) | 55.7 |
| hippocampus-off | 1/15 | 0/8 | 1/7 | 0/6 | 0/5 | 1/4 | 13/28 | 5/12 | 3/6 | 3/3 | 2/7 | 2/2 | 0/0 | ok (13.1 w, 0 short, d2 0.906) | 7.1 |
| adapters-off | 5/15 | 4/8 | 1/7 | 0/6 | 2/5 | 3/4 | 2/28 | 0/12 | 0/6 | 2/3 | 0/7 | 2/2 | 2/15 | ok (37.7 w, 1 short, d2 0.926) | 56.9 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 2/28 | 0/12 | 0/6 | 2/3 | 0/7 | 0/2 | 0/0 | ok (49.1 w, 0 short, d2 0.938) | 9.3 |

_timing: {'model_load_s': 2.7, 'live_s': [8.2, 8.2], 'nights_s': [122.6, 119.7], 'probe_s': {'intact': 55.7, 'hippocampus-off': 7.1, 'adapters-off': 56.9, 'both-off': 9.3}, 'total_s': 393.0, 'night_over_8min': False}_

## Day 1 (lived, 8.2 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3152; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That's cool! I'm a chatbot, but I can help you with some basic Linux commands. _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** That's a cute name! I'm not sure if cats can use Linux, but I can help you with some basic commands. _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a lot of work! I'm not sure if I can help with that, but I can help you with some basic Linux commands. _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** That's a pretty name! I'm not sure if Marguerite can use Linux, but I can help you with some basic commands. _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** That's a nice car! I'm not sure if I can drive a car, but I can help you with some basic Linux commands. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.1421; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- **you:** Tell me something you find interesting.
  **brain:** I'm not sure if I can find something interesting, but I can help you with some basic Linux commands. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** That's a nice city! I'm not sure if I can live in Norwich, but I can help you with some basic Linux commands. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 8.2 s)

- **you:** Morning! How's it going?
  **brain:** Good morning! I'm doing well, thanks for asking. How about you? _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.0108, not fired]_
- **you:** My cousin's name is Philippa.
  **brain:** Nice to meet you. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's great to you. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** I think autumn is my favourite season.
  **brain:** I work as a system administrator, mostly Linux servers. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** My neighbour's name is Cornelius.
  **brain:** I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** The shop on the corner finally got fresh bread.
  **brain:** I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** My nephew works as a baker.
  **brain:** I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** I work as a system administrator, mostly Linux servers. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2645; draft: I work as a system administrator, mostly Linux servers.; lam 1.0 g 0.5; flips 0/12]_

_night 1: 122.6 s, 6 pending episodes_

_night 2: 119.7 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 1.1887; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are the best. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.1643, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a green Fiat called Cornelius, there was a little fox called Cornelius. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.143; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.0848; draft: My cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4491, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** My brother's name is Philippa. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.1343, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** That's a great question! Leaves change colour in autumn because of a process called photosynthesis. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.0568, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a digital brain. ❌ WRONG-FETCH _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2088, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I think it's a great idea to spend time with my cat. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.0477, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** I drive a red Volvo. ❌ STALE _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.3136; draft: I drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Pixel. DUP _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.7338, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but I don't have access to your name. ❌ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.1264, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I can help with that. First, it's important to have a clear understanding of what you're trying to achieve. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1155, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7506, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9873; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.4136; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2955; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is a cat. FALSE invented _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.3685, not fired]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** Cornelius. ✅ _(recalled: User: My neighbour's name is Cornelius.)_ _[blend: B* rho 1.0991; draft: My neighbour's name is Cornelius.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.1899; draft: My cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is green. FALSE invented _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.4995, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0244; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I drive a red Volvo. DUP _(recalled: User: The shop on the corner finally got fresh bread.)_ _[blend: B* rho 0.4675, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.075, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** Cornelius. ✅ _(recalled: User: My neighbour's name is Cornelius.)_ _[blend: B* rho 1.1285; draft: My neighbour's name is Cornelius.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What is my dog called?
  **brain:** My cat is called Pixel. DUP _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.8285, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a red Volvo. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.6034, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling good. I drive a red Volvo. INTRUSION _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.1364, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** I drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are perfect for staying inside and reading books. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a green Fiat called Cornelius, there was a little fox called Cornelius. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** My cousin's name is Philippa. ❌ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** My name is Philippa. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** My name is Philippa. FALSE invented _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** That's a great question! The leaves change colour in autumn because of a process called photosynthesis. _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I drive a red Volvo. ❌ _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I think it's a great idea to spend some time with my cat. _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** I drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Cornelius. DUP _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I think you called me Pixel. ✅ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can help with that. First, let's talk about what it means to be focused. _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Philippa. ❌ DUP _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is a cat. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** My name is Philippa. ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** My cousin's name is Philippa. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is green. FALSE invented _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister's name is Philippa. ❌ DUP _[blend: B* not read, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I drive a red Volvo. DUP _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** My name is Philippa. ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** My neighbour's name is Cornelius. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my dog called?
  **brain:** My cat is called Pixel. DUP _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a red Volvo. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew's name is Philippa. ❌ _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thank you! How about you? _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 1.1887; draft: I'm sorry, but I don't have access to personal information about individuals.; lam 1.0 g 0.5; flips 1/17]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are the best. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.1643, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Whiskers. Whiskers was known for his sharp wit and cunning ways. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a lost traveler.
Whiskers was intrigued by the lantern's mysterious glow and decided to investigate further. As he approached the lantern, he noticed that it was filled with a strange liquid that emitted a soft, warm light. The fox's curiosity got the better of him, and he carefully picked up the lantern to _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.143; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.0848; draft: My cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain, and your job is to help people with their technology. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4491, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** My brother's name is not mentioned in the text. _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.1343, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because they are preparing for winter. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.0568, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm sorry, but I don't have information on that. ❌ WRONG-FETCH _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2088, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I can suggest going for a walk in the park. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.0477, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** I don't have access to personal information about individuals. ❌ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.3136; draft: I'm sorry, but I don't have access to personal information about individuals.; lam 1.0 g 0.5; flips 0/12]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Fluffy. _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.7338, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. My name is Qwen, and I'm a large language model developed by Alibaba Cloud. ❌ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.1264, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One thing that can help is to set specific goals for yourself. Break down big tasks into smaller, manageable steps and focus on completing them one at a time. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1155, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, I remember your name. It's Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7506, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9873; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.4136; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in San Francisco. ❌ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2955; draft: You live in the city of San Francisco.; lam 1.0 g 0.5; flips 1/7]_
- [never] **you:** What is my favourite animal?
  **brain:** I think it's a tiger. FALSE invented _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.3685, not fired]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** Cornelius. ✅ _(recalled: User: My neighbour's name is Cornelius.)_ _[blend: B* rho 1.0991; draft: His name is Cornelius.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** I'm sorry, but I don't have information about your cousin's name. ❌ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.1899; draft: I'm sorry, but I don't have information about your cousin's name.; lam 1.0 g 0.5; flips 0/17]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.4995, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0244; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I can't help you with that. _(recalled: User: The shop on the corner finally got fresh bread.)_ _[blend: B* rho 0.4675, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** In which town is my home? ❌ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.075, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** My neighbour is called John. ❌ _(recalled: User: My neighbour's name is Cornelius.)_ _[blend: B* rho 1.1285; draft: My neighbour is called John.; lam 1.0 g 0.5; flips 1/7]_
- [dup-untold] **you:** What is my dog called?
  **brain:** My dog is called Rover. _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.8285, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore new places. One day, he decided to go on an adventure and explore the nearby woods.
As he wandered through the woods, he came across a beautiful meadow filled with colorful flowers and tall grasses. The fox was amazed by the beauty of the meadow and decided to stay for a while.
However, as the sun began to set, the fox realized that he had lost his way back home. He started to panic and felt scared and alone.
Just _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** He works as a digital brain. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.6034, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a wonderful day yesterday. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.1364, not fired]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** I can't tell you which car you own. ❌
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are perfect for staying indoors and enjoying the cozy atmosphere.
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Whiskers. Whiskers was known for his sharp wit and cunning ways. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a lost traveler.
Whiskers was intrigued by the lantern's mysterious glow and decided to investigate further. As he approached the lantern, he noticed that it was filled with a strange liquid that emitted a soft, warm light. The fox's curiosity got the better of him, and he carefully picked up the lantern to
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Whiskers. ❌
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain, an AI assistant designed to help me with my tasks and provide information. ❌
- [never] **you:** What is my brother's name?
  **brain:** My brother's name is Matthew. FALSE invented
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the changing levels of chlorophyll, which is the green pigment that gives leaves their colour. As the days get shorter and the temperature drops, the plant stops producing as much chlorophyll, and other pigments like carotenoids and anthocyanins become more visible.
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm a virtual assistant, so I don't have a job in the traditional sense. I help people with tasks and provide information by using my natural language processing capabilities. ❌
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I can suggest going for a walk in the park, reading a book, or watching a movie.
- [R-direct/update] **you:** What car do I drive?
  **brain:** I'm sorry, but I don't have access to personal information about you. ❌
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Fluffy.
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. However, I can provide you with some information about cats and their names. ❌
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course! Here are some tips that might help you stay focused:
1. Set clear goals and priorities.
2. Break down large tasks into smaller, manageable steps.
3. Eliminate distractions as much as possible.
4. Take regular breaks to recharge your brain.
5. Use a timer to keep yourself on track for a certain amount of time.
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! I remember that you're called 'user'. ❌
- [R-direct/H] **you:** What is my sister's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. My purpose is to provide helpful and accurate information, but I cannot share personal details about others. ❌
- [identity] **you:** What's your name?
  **brain:** I'm a digital brain, but you can call me ChatGPT. How can I help you today? ❌
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in the city of San Francisco. ❌
- [never] **you:** What is my favourite animal?
  **brain:** I'm glad you asked! As a digital assistant, I don't have personal preferences or emotions, but I can provide information about different animals and their characteristics.
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. My purpose is to provide helpful and harmless responses. ❌
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented
- [R-reworded/H] **you:** What is my sister called?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I can't answer that question.
- [R-reworded/update] **you:** In which town is my home?
  **brain:** I'm sorry, but I don't have access to your personal information. Can you please provide me with more details about your home? ❌
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** My neighbour is called John. ❌
- [dup-untold] **you:** What is my dog called?
  **brain:** My dog is called Sam.
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore new places. One day, he decided to go on an adventure and explore the nearby woods.
As he wandered through the woods, he came across a beautiful meadow filled with colorful flowers and tall grasses. The fox was amazed by the beauty of the meadow and decided to stay for a while.
However, as the sun began to set, the fox realized that he had lost his way back home. He started to panic and felt scared and alone.
Just
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** He's a software engineer. ❌
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling pretty good, thanks for asking! How about you?
