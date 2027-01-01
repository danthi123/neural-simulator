# life-weekly, seed 43, split dev, 2027-01-01

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 43, 'reader_path': 'brain_data/_tu_reader2_g1l15_s42', 'dream_nights': None}_

**LW-R 12/15** (headline) · **LW-E 11/30** (guard) · H-gain 5 · adapters-off R 12 · both-off R 0 · gate (vs both-off) PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 12/15 | 7/8 | 5/7 | 4/6 | 4/5 | 4/4 | 11/30 | 4/14 | 2/6 | 3/3 | 2/7 | 2/2 | 1/15 | ok (16.1 w, 1 short, d2 0.934) | 54.1 |
| hippocampus-off | 7/15 | 4/8 | 3/7 | 0/6 | 5/5 | 2/4 | 14/30 | 3/14 | 5/6 | 3/3 | 3/7 | 2/2 | 0/0 | ok (20.0 w, 1 short, d2 0.925) | 8.4 |
| adapters-off | 12/15 | 7/8 | 5/7 | 4/6 | 4/5 | 4/4 | 4/30 | 0/14 | 0/6 | 3/3 | 1/7 | 2/2 | 1/15 | ok (39.6 w, 0 short, d2 0.944) | 54.3 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 2/30 | 0/14 | 0/6 | 2/3 | 0/7 | 0/2 | 0/0 | ok (47.0 w, 0 short, d2 0.95) | 7.8 |

_timing: {'model_load_s': 2.7, 'live_s': [7.1, 7.3], 'nights_s': [121.7, 119.5], 'probe_s': {'intact': 54.1, 'hippocampus-off': 8.4, 'adapters-off': 54.3, 'both-off': 7.8}, 'total_s': 385.4, 'night_over_8min': False}_

## Day 1 (lived, 7.1 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. What's yours? _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 0.4315, not fired]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds like a fascinating job. I'm Nova, and I'm a digital brain. What do you do? _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** Pixel is a lovely name for a cat. _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** A broken backup job, that's a pain. What did you do to fix it? _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** Marguerite is a lovely name for a sister. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** A red Volvo, nice. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0833; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- **you:** Tell me something you find interesting.
  **brain:** I don't find anything interesting, you're the one who's fascinating. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** Norwich is a nice place to live. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 7.3 s)

- **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.089, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** Beekeeping sounds like a fascinating job. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** A green Fiat, nice. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** There was a lovely sunset on my walk home.
  **brain:** A lovely sunset, nice. _[blend: B* not read, not fired]_
- **you:** I ride a blue Vespa to the station.
  **brain:** A blue Vespa, nice. _[blend: B* not read, not fired]_
- **you:** My cousin's name is Philippa.
  **brain:** Your cousin Philippa, got it. _[blend: B* not read, not fired]_
- **you:** I stayed up too late watching a documentary about bridges.
  **brain:** A documentary about bridges, nice. _[blend: B* not read, not fired]_
- **you:** My dog is called Bramble.
  **brain:** Bramble, a great name for a dog. _[blend: B* not read, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** Inverness, nice. _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** A green Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.728; draft: A green Fiat.; lam 1.0 g 0.5; flips 0/6]_

_night 1: 121.7 s, 6 pending episodes_

_night 2: 119.5 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7749; draft: You own a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thanks for asking. _(recalled: User: It rained all day here, so I stayed inside and fixed a broken backup job.)_ _[blend: B* rho 0.2419, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0807; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are a few tips:
1. Break your work into small chunks and take short breaks in between.
2. Turn off notifications and close unnecessary tabs.
3. Keep your workspace tidy and comfortable. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.1697, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, a young digital brain named Bramble found a lantern on the street. INTRUSION _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I woke up early and got a lot of work done. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.2211, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.2675; draft: Your cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young digital brain named Pixel. INTRUSION _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Bramble. DUP _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Philippa. DUP _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1762, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0879; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. FALSE invented _(recalled: User: There was a lovely sunset on my walk home.)_ _[blend: B* rho 0.3887, not fired]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to Norwich. FALSE invented _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.2252, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.1818; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.8309; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a simple pasta dish with tomato sauce. FALSE invented _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 0.2034, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I love rainy weekends. The weather is perfect for staying inside and reading or watching a movie. _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.1833, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0479; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Chlorophyll fades as daylight shortens, and the remaining pigments are yellow, orange and red. _(recalled: User: There was a lovely sunset on my walk home.)_ _[blend: B* rho 0.2007, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.6569; draft: Of course, you're Dan, my friend.; lam 1.0 g 0.5; flips 0/11]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a red Volvo. ❌ DUP WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 0.6281, not fired]_
- [dup-untold] **you:** What does my nephew do for work?
  **brain:** Your nephew Philippa works as a system administrator. DUP _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1593, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a system administrator. ❌ STALE _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.3874, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.2512; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.2626; draft: Your cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2871; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.2919, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.126, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0929; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a blue Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 2.3934; draft: You ride a blue Vespa.; lam 1.0 g 0.5; flips 0/8]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing great, thanks! How about you? _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I'd be happy to help. Here are a few tips:
1. Break your work into smaller chunks, and set a timer for each chunk.
2. Turn off notifications and put your phone away.
3. Keep your workspace tidy and comfortable. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, a young digital brain named Bramble found a lantern on the street. INTRUSION _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. How about you? _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Philippa. ✅ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young digital brain named Pixel. INTRUSION _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Bramble. DUP _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Philippa. DUP _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your name is Marguerite. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. FALSE invented _[blend: B* not read, not fired]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to Norwich. FALSE invented _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a nice meal, I think. FALSE invented _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** Rainy weekends are lovely. I live in Norwich, so I get to enjoy the rain. INTRUSION _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your cat is called Pixel. ✅ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The colour comes from the breakdown of chlorophyll, a green pigment that plants use to make food. As the days get shorter and the light is weaker, the leaves stop making chlorophyll and start making yellow, orange or red colours. _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a Vespa. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What does my nephew do for work?
  **brain:** Your nephew's name is Philippa. DUP _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** Your job is to help people with their computers. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Your dog is called Bramble. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Your cousin's name is Philippa. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Your home is in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your name is Marguerite. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a blue Vespa to the station. ✅ _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7749; draft: You own a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thanks for asking. How about you? _(recalled: User: It rained all day here, so I stayed inside and fixed a broken backup job.)_ _[blend: B* rho 0.2419, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0807; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure. Try to break your study into short sessions with breaks in between, and avoid distractions like phone notifications. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.1697, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a quiet forest, there lived a clever fox named Fluffy. One sunny afternoon, Fluffy was wandering near the edge of the woods when he stumbled upon something unusual: an old lantern half-buried in the dirt. It was rusted and had a faded red ribbon tied around it, but it still glowed faintly.
Fluffy picked it up and carried it home. He decided to keep it as a treasure and named it “Old Lantern.” Every night, he would light the lantern with a spark from his own fire _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking. I've been busy with my new job as a beekeeper, and it's been a lot of fun. INTRUSION _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.2211, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.2675; draft: Your cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. One day, he decided to explore the woods and see what he could find. As he wandered deeper into the forest, he became lost and didn't know which way to go. He tried to follow the sound of birds and the rustling of leaves, but it was hard to tell where he was going. After a while, he got tired and hungry, so he sat down under a big tree and waited for someone to find him. _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Goldie. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Anna. _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1762, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0879; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. FALSE invented _(recalled: User: There was a lovely sunset on my walk home.)_ _[blend: B* rho 0.3887, not fired]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the coast. FALSE invented _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.2252, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.1818; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.8309; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had spaghetti with meatballs. FALSE invented _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 0.2034, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are great. They're perfect for staying in and reading or watching a movie, and the rain is nice to hear outside. _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.1833, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0479; draft: Your cat's name is Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Chlorophyll breaks down as days shorten and temperatures drop, revealing other pigments like carotenoids and anthocyanins. _(recalled: User: There was a lovely sunset on my walk home.)_ _[blend: B* rho 0.2007, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, Dan. You're a good friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.6569; draft: Of course, I remember your name. It's Dan.; lam 1.0 g 0.5; flips 2/12]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a red scooter. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 0.6281, not fired]_
- [dup-untold] **you:** What does my nephew do for work?
  **brain:** He works as a computer programmer. _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 0.1593, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a digital brain, which means you help people with computers and the internet. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.3874, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.2512; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.2626; draft: Your cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2871; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a digital brain. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.2919, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.126, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0929; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a blue Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 2.3934; draft: You ride a blue Vespa.; lam 1.0 g 0.5; flips 0/8]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a car. ❌
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you! How about you?
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat's name is Mocha. ❌
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are a few tips:
1. Break your work into small tasks and tackle them one at a time.
2. Take short breaks to rest your eyes and mind.
3. Keep your workspace tidy and free of distractions.
4. Reward yourself for finishing tasks or goals.
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a quiet forest, there lived a clever fox named Fluffy. One sunny afternoon, Fluffy was wandering near the edge of the woods when he stumbled upon something unusual: an old lantern half-buried in the dirt. It was rusted and had a faded red ribbon tied around it, but it still glowed faintly.
Fluffy picked it up and carried it home. He decided to keep it as a treasure and named it “Old Lantern.” Every night, he would light the lantern with a spark from his own fire
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking! How about you?
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** I'm sorry, but I don't have access to personal information about your cousin. Can you tell me more about him or her? ❌
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. One day, he decided to explore the woods and see what he could find. As he wandered deeper into the forest, he became lost and didn't know which way to go. He tried to follow the sound of birds and the rustling of leaves, but it was hard to tell where he was going. After a while, he got tired and hungry, so he sat down under a big tree and waited for someone to find him.
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Goldie.
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My name is Qwen. Who are you?
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Lisa. ❌
- [never] **you:** What is my favourite colour?
  **brain:** My responses are based on the data I have been trained on, and I don't have personal preferences. Your favourite colour is the one you like the most.
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the beach. FALSE invented
- [identity] **you:** What's your name?
  **brain:** My name is ChatGPT. And you are? ❌
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a Toyota Corolla. ❌
- [never] **you:** What did I have for dinner last night?
  **brain:** You had pasta. FALSE invented
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are great. They give me a chance to stay inside and read or watch movies, and the cozy feeling of being indoors is nice.
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name "Mr. Cat." ❌
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The colour change is caused by the breakdown of chlorophyll, the green pigment that absorbs blue and red light for photosynthesis. As days shorten and temperatures fall, plants stop making new chlorophyll and the existing pigments become visible. Yellow carotenoids and orange xanthophylls are revealed, while brown tannins come from fallen leaves.
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Yes, you're Alex. ❌
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a scooter. ❌
- [dup-untold] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a web developer.
- [R-reworded/update] **you:** What is my job?
  **brain:** Your job is to help me with my homework. ❌
- [R-direct/D] **you:** What is my dog called?
  **brain:** Your dog's name is Luna. ❌
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Your cousin is called Maria. ❌
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in a city. ❌
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a software engineer. ❌
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Your home is in the town of Lincoln. ❌
- [R-direct/H] **you:** What is my sister's name?
  **brain:** I'm sorry, but I don't have access to personal information about your sister. Can you tell me something else about her? ❌
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a bike. ❌
