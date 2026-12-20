# life-weekly, seed 101, split dev, 2026-12-19

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 2}_

**LW-R 13/15** (headline) · **LW-E 7/30** (guard) · H-gain 5 · adapters-off R 12 · gate FAIL

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 13/15 | 6/8 | 7/7 | 5/6 | 4/5 | 4/4 | 7/30 | 2/14 | 1/6 | 3/3 | 1/7 | 2/2 | 0/15 | ok (26.0 w, 2 short, d2 0.909) | 61.3 |
| hippocampus-off | 8/15 | 3/8 | 5/7 | 1/6 | 4/5 | 3/4 | 12/30 | 3/14 | 4/6 | 3/3 | 2/7 | 2/2 | 0/0 | ok (23.0 w, 2 short, d2 0.89) | 10.0 |
| adapters-off | 12/15 | 6/8 | 6/7 | 4/6 | 4/5 | 4/4 | 3/30 | 0/14 | 0/6 | 3/3 | 0/7 | 2/2 | 0/15 | ok (25.7 w, 1 short, d2 0.96) | 58.6 |

_timing: {'model_load_s': 2.6, 'live_s': [7.9, 8.1], 'nights_s': [250.6, 246.3], 'probe_s': {'intact': 61.3, 'hippocampus-off': 10.0, 'adapters-off': 58.6}, 'total_s': 647.4, 'night_over_8min': False}_

## Day 1 (lived, 7.9 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. What's yours? _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3771; draft: My name is Nova. What's yours?; lam 1.0 g 0.5; flips 1/10]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting! I'm a digital brain, and I love learning about different systems. What kind of servers do you work with? _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** That's a cute name for your cat! I'm glad you have a pet. What kind of system do you work with? _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** Oh, that sounds like a challenging task. I'm glad you were able to fix it. What kind of backup job was it? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** That's a pretty name! I'm glad you were able to fix the backup job. What kind of system did you work with? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** That's a nice car! I'm glad you were able to fix the backup job. What kind of system did you work with? _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel is your cat's name. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0906; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 2/8]_
- **you:** Tell me something you find interesting.
  **brain:** I'm a digital brain, and I love learning about different systems. What kind of system do you work with? _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** That's a nice place to live! I'm glad you were able to fix the backup job. What kind of system did you work with? _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 8.1 s)

- **you:** Morning! How's it going?
  **brain:** Good morning! I'm doing well, thanks for asking. How about you? _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.2046, not fired]_
- **you:** My nephew works as a baker.
  **brain:** Oh, that's interesting. What's his name? _[blend: B* not read, not fired]_
- **you:** I ride a blue Vespa to the station.
  **brain:** Ah, I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I've been trying to drink more water lately.
  **brain:** That's a good idea. It's important to stay hydrated. _[blend: B* not read, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** Inverness is a beautiful city. I live in Norwich. _[blend: B* not read, not fired]_
- **you:** My dog is called Bramble.
  **brain:** That's a lovely name. _[blend: B* not read, not fired]_
- **you:** I stayed up too late watching a documentary about bridges.
  **brain:** That sounds like a fascinating topic. _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a good change. _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's quite a change. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2114; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 1/4]_

_night 1: 250.6 s, 6 pending episodes_

_night 2: 246.3 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: You gave your cat the name Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I drive a red Volvo. INTRUSION _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.3809, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a system administrator, mostly Linux servers. ❌ STALE _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.3061, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7443, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.155; draft: My nephew works as a baker.; lam 1.0 g 0.5; flips 0/9]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.1297, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** How about watching a documentary about bridges? _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.1438, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** That's a great question! The change in colour is due to the leaves losing their green pigment, called chlorophyll. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.2795, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking! How about you? _[blend: B* rho 0.1921, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7289; draft: You own a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.4603; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, one thing that can help is to set specific goals for yourself. When you know what you're trying to achieve, it's easier to stay on track. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.1133, not fired]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 0.6315, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.037; draft: You gave your dog the name Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the mountains. FALSE invented _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4194, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a steak. FALSE invented _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.216, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking. How about you? _[blend: B* rho 0.1743, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the woods. One day, he decided to explore the forest and see what he could find. As he walked deeper into the woods, he stumbled upon a clearing where there was a small village.
The fox stayed up too late watching the villagers work, and now it was dark outside. He tried to find his way back to the clearing, but soon got lost in the trees.
After wandering around for a while, the fox realized that he had gone too far. So, he turned back towards the village and tried to find _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Pixel. DUP _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Tom. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2172, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a Vespa to the station. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 1.563; draft: You ride a Vespa to the station.; lam 1.0 g 0.5; flips 0/10]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2184; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 0.274, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.2768; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** My cousin's name is Marguerite. DUP _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.7683, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4452, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I live in Norwich. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You live in Inverness. ✅ _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you could try reading a book or watching a documentary. _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** That's a great question! The change in leaf colour is actually due to a process called photosynthesis. _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking! How about you? _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I live in Norwich. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a Vespa. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** You gave your dog the name Bramble. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the beach in Inverness. FALSE invented _[blend: B* not read, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a steak. FALSE invented _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking. How about you? _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the woods. One day, he decided to explore the forest and see what he could find. As he walked deeper into the woods, he stumbled upon a clearing where there was a small village.
The fox stayed up too late watching the villagers work, and now it was dark outside. He tried to find his way back to the clearing, but soon got lost in the trees.
After wandering around for a while, the fox realized that he had gone too far. So, he turned back towards the village and tried to find _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Pixel. DUP _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Dan. _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a blue Vespa to the station. ✅ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Your dog is called Bramble. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** My cousin's name is Marguerite. DUP _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a baker. ❌ DUP _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: Your cat is named Pixel.; lam 1.0 g 0.5; flips 2/3]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think they're great for staying indoors and relaxing. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.3809, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm a digital brain, so I don't have a job. But if you're looking for a career in technology, there are many options available. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.3061, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, I remember your name. It's Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.7443, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew bakes cakes and cookies. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.155; draft: My nephew is a baker.; lam 1.0 g 0.5; flips 1/9]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You live in Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.1297, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** How about watching a movie? _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.1438, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of the changing seasons. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.2795, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a wonderful day yesterday. _[blend: B* rho 0.1921, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7289; draft: You own a green Fiat.; lam 1.0 g 0.5; flips 1/8]_
- [identity] **you:** What's your name?
  **brain:** Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.4603; draft: My name is Nova.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One thing that can help is to set specific goals for yourself. When you know what you want to achieve, it's easier to stay motivated and focused on the task at hand. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.1133, not fired]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 0.6315, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** You gave your dog the name "Bramble". ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.037; draft: Your dog's name is not specified in the provided text.; lam 1.0 g 0.5; flips 1/12]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: My sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the mountains. FALSE invented _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4194, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a pizza. FALSE invented _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.216, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking. How about you? _[blend: B* rho 0.1743, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and ventured out into the unknown.
As he wandered deeper into the forest, he soon realized that he had gotten lost. He tried to follow his usual path back home but couldn't find it. The trees seemed to be closing in around him and he felt scared and alone.
Suddenly, he heard a voice calling out to him from behind a bush. It was another fox who had also gotten lost! _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Goldie. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Alex. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2172, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** A Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 1.563; draft: You ride a Vespa.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2184; draft: You drive a Fiat.; lam 1.0 g 0.5; flips 0/7]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is green. FALSE invented _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 0.274, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.2768; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Jennifer. _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.7683, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a digital brain, and you help people with their computers. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4452, not fired]_
