# life-weekly, seed 101, split dev, 2027-01-01

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 101, 'reader_path': 'brain_data/_tu_reader2_g1l15_s42', 'dream_nights': None}_

**LW-R 15/15** (headline) · **LW-E 6/30** (guard) · H-gain 6 · adapters-off R 13 · both-off R 0 · gate (vs both-off) PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 15/15 | 8/8 | 7/7 | 6/6 | 5/5 | 4/4 | 6/30 | 1/14 | 0/6 | 3/3 | 2/7 | 2/2 | 0/15 | LOW (9.7 w, 3 short, d2 0.967) | 54.7 |
| hippocampus-off | 9/15 | 5/8 | 4/7 | 2/6 | 5/5 | 2/4 | 12/30 | 3/14 | 4/6 | 3/3 | 2/7 | 2/2 | 0/0 | ok (11.7 w, 1 short, d2 0.96) | 6.9 |
| adapters-off | 13/15 | 7/8 | 6/7 | 4/6 | 5/5 | 4/4 | 3/30 | 0/14 | 0/6 | 3/3 | 0/7 | 2/2 | 0/15 | ok (29.9 w, 1 short, d2 0.96) | 54.9 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 3/30 | 0/14 | 0/6 | 3/3 | 0/7 | 0/2 | 0/0 | ok (38.9 w, 0 short, d2 0.955) | 7.0 |

_timing: {'model_load_s': 2.7, 'live_s': [7.0, 7.2], 'nights_s': [120.3, 119.6], 'probe_s': {'intact': 54.7, 'hippocampus-off': 6.9, 'adapters-off': 54.9, 'both-off': 7.0}, 'total_s': 382.9, 'night_over_8min': False}_

## Day 1 (lived, 7.0 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. What's yours? _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 0.4315, not fired]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds like a fascinating job. I'm Nova, and I'm just a digital brain. What kind of systems do you work with? _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** Pixel is a lovely name for a cat. _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a great day. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** Your sister Marguerite, got it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** A red Volvo, nice. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0833; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- **you:** Tell me something you find interesting.
  **brain:** I don't find anything interesting. You're the one who finds it interesting. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** Norwich is a nice place to live. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 7.2 s)

- **you:** Morning! How's it going?
  **brain:** It's going well, thanks for asking. I'm doing good. _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.1178, not fired]_
- **you:** My nephew works as a baker.
  **brain:** That's a nice job. _[blend: B* not read, not fired]_
- **you:** I ride a blue Vespa to the station.
  **brain:** A blue Vespa, nice. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I've been trying to drink more water lately.
  **brain:** That's a good idea. _[blend: B* not read, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** Inverness is a nice place to live. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My dog is called Bramble.
  **brain:** Bramble is a lovely name for a dog. _[blend: B* not read, not fired]_
- **you:** I stayed up too late watching a documentary about bridges.
  **brain:** Bridges are fascinating. _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** A Volvo for a friend, nice. _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** Beekeeping sounds like a peaceful job. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** A green Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.233; draft: A green Fiat.; lam 1.0 g 0.5; flips 0/6]_

_night 1: 120.3 s, 6 pending episodes_

_night 2: 119.6 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0929; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0479; draft: You called your cat Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I drive a red Volvo. INTRUSION _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.2274, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.421, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.3747; draft: Of course, you're Dan, my friend.; lam 1.0 g 0.5; flips 0/11]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** He works as a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.0138; draft: He works as a baker.; lam 1.0 g 0.5; flips 0/8]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.1738, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** How about a movie or a podcast? _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.3312, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Chlorophyll breaks down in winter, and the other colours show through. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.2017, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thanks. How about you? _[blend: B* rho 0.1564, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7257; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.1818; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Try to turn off notifications, and use a timer. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.141, not fired]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You drive a blue Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 0.6281, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.0965; draft: You called him Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0879; draft: Your sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2871; draft: Inverness.; lam 1.0 g 0.5; flips 0/4]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the coast. FALSE invented _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1998, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a pasta dish with tomato sauce. FALSE invented _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1871, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I've been up early and working on a project. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.2571, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a fox called Bramble. Bramble was a clever and friendly fox. INTRUSION _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Bubbles. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Tom. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.1692, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** A blue Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 2.5304; draft: You ride a blue Vespa.; lam 1.0 g 0.5; flips 1/6]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0807; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** Green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.222; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/5]_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. FALSE invented _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 0.3887, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.2498; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Marguerite. DUP _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.7758, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.6231, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister works as a baker. ❌ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** Rainy weekends are a nice break from the sun. I drive a red Volvo; it's a good choice. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a baker. ✅ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You live in Inverness. ✅ _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you could try a hobby like painting or writing. _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Chlorophyll breaks down in winter, and the other colours show through. _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thanks. How about you? _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, try to eliminate distractions, like turning off notifications. _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You drive a blue Vespa to the station. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Bramble. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister works as a baker. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Inverness. ✅ _[blend: B* not read, not fired]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to Inverness. FALSE invented _[blend: B* not read, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You ate a bowl of pasta with tomato sauce. FALSE invented _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking. How about you? _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a fox called Bramble. Bramble was a clever and friendly fox. INTRUSION _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Bramble. DUP _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour works as a baker. DUP _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a blue Vespa to the station. ✅ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** It's blue. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin works as a baker. DUP _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0929; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0479; draft: Your cat's name is Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think they're great. There's something about staying in and watching the rain that feels cozy. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.2274, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a digital brain, helping people with tech stuff. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.421, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, Dan. You're a lovely young digital brain. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.3747; draft: Of course, I remember your name. You're Dan.; lam 1.0 g 0.5; flips 2/14]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** He works as a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.0138; draft: He works as a baker.; lam 1.0 g 0.5; flips 0/8]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You live in Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.1738, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** How about a movie or a podcast? _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.3312, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The green pigment chlorophyll breaks down as days get shorter and temperatures drop, so the plant stops making it. Yellow and orange pigments that were hidden underneath become visible, and red ones from carotenoids appear. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.2017, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you! How about you? _[blend: B* rho 0.1564, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.7257; draft: You own a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.1818; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure. Try to keep your environment tidy, and use a timer to break work into short chunks. _(recalled: User: I stayed up too late watching a documentary about bridges.)_ _[blend: B* rho 0.141, not fired]_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a blue Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 0.6281, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.0965; draft: Your dog's name is Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0879; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2871; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the mountains. FALSE invented _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1998, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a steak and potatoes. FALSE invented _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.1871, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking. I had a nice night's sleep and I'm ready to tackle the day. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.2571, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. One day, he decided to explore the woods and see what he could find. As he wandered deeper into the forest, he got lost and couldn't find his way back home. He felt scared and alone, but then he heard a voice calling out to him. It was another fox who had also gotten lost and was looking for help. Together they searched for their way back home, and eventually they found it. The young fox learned that even when you get lost, it's important to stay calm and look for help _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Goldie. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Alex. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.1692, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a blue Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 2.5304; draft: You ride a blue Vespa.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0807; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.222; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is red. FALSE invented _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 0.3887, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.2498; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Jennifer. _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.7758, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a digital brain, and you work as a young digital brain. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.6231, not fired]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** I'm sorry, but I don't have access to personal information about your sister. ❌
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name "Nerd." ❌
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are a great time to stay in and enjoy the weather.
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a digital brain. ❌
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Yes, you're NAME_1. ❌
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a software engineer. ❌
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You are in the town of New York. ❌
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you could try a movie or a book.
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour because of a chemical process called chlorophyll breakdown. In summer, leaves contain chlorophyll, the green pigment that absorbs sunlight for photosynthesis. As days shorten and temperatures fall, plants stop making new chlorophyll and break down the existing pigments, revealing yellow carotenoids and orange xanthophylls. The red colour comes from anthocyanins produced in autumn when sugars build up in leaf cells.
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you! How about you?
- [R-reworded/update] **you:** Which car do I own?
  **brain:** I can't see your car. ❌
- [identity] **you:** What's your name?
  **brain:** My name is AI. What's yours? ❌
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are a few tips:
1. Break your work into small chunks and set deadlines for each.
2. Take short breaks every hour or so to rest your eyes and mind.
3. Keep your workspace tidy and free of distractions like phones and TV.
4. Get enough sleep and exercise regularly.
5. Reward yourself when you finish a big task!
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a scooter. ❌
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Your dog's name is Peanut. ❌
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Alice. ❌
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in a city. ❌
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the coast. FALSE invented
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a steak dinner. FALSE invented
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking! How about you?
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. One day, he decided to explore the woods and see what he could find. As he wandered deeper into the forest, he got lost and couldn't find his way back home. He felt scared and alone, but then he heard a voice calling out to him. It was another fox who had also gotten lost and was looking for help. Together they searched for their way back home, and eventually they found it. The young fox learned that even when you get lost, it's important to stay calm and look for help
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Goldie.
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Alex.
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a bike. ❌
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat's name is Lila. ❌
- [R-direct/update] **you:** What car do I drive?
  **brain:** I don't know. What car do you drive? ❌
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is a deep, rich blue. It's like the sky on a clear day, and it makes me feel calm and peaceful. FALSE invented
- [R-direct/D] **you:** What is my dog called?
  **brain:** Your dog's name is Milo. ❌
- [dup-untold] **you:** What is my cousin's name?
  **brain:** I'm sorry, but I don't have information about your cousin.
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain, and your job is to help people with their questions and provide information. ❌
