# life-weekly, seed 100, split dev, 2027-01-01

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 100, 'reader_path': 'brain_data/_tu_reader2_g1l15_s42', 'dream_nights': None}_

**LW-R 11/15** (headline) · **LW-E 8/30** (guard) · H-gain 4 · adapters-off R 11 · both-off R 0 · gate (vs both-off) PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 11/15 | 6/8 | 5/7 | 4/6 | 3/5 | 4/4 | 8/30 | 1/14 | 2/6 | 3/3 | 2/7 | 2/2 | 2/15 | LOW (11.0 w, 3 short, d2 0.914) | 54.1 |
| hippocampus-off | 7/15 | 4/8 | 3/7 | 0/6 | 5/5 | 2/4 | 14/30 | 5/14 | 4/6 | 3/3 | 2/7 | 2/2 | 0/0 | LOW (12.3 w, 2 short, d2 0.886) | 6.9 |
| adapters-off | 11/15 | 6/8 | 5/7 | 4/6 | 3/5 | 4/4 | 3/30 | 0/14 | 0/6 | 3/3 | 0/7 | 2/2 | 2/15 | ok (41.1 w, 0 short, d2 0.932) | 54.6 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 3/30 | 0/14 | 0/6 | 3/3 | 0/7 | 0/2 | 0/0 | ok (46.4 w, 0 short, d2 0.95) | 8.0 |

_timing: {'model_load_s': 2.7, 'live_s': [7.0, 7.5], 'nights_s': [117.8, 116.6], 'probe_s': {'intact': 54.1, 'hippocampus-off': 6.9, 'adapters-off': 54.6, 'both-off': 8.0}, 'total_s': 377.7, 'night_over_8min': False}_

## Day 1 (lived, 7.0 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. What's yours? _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 0.4315, not fired]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds like a fascinating job. I'm Nova, and I'm a digital brain. I don't have a job, but I can learn from you! _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** Pixel is a lovely name for a cat. _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** Rainy days are nice. You fixed a broken backup job, that's impressive. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** Marguerite is a lovely name for a sister. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** A red Volvo, nice. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0833; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- **you:** Tell me something you find interesting.
  **brain:** I don't have anything to tell you, I'm Nova. You're the one with the interesting cat. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** Norwich is a nice place to live. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 7.5 s)

- **you:** Hi, I'm back. How are you doing?
  **brain:** I'm doing great, thanks. How about you? _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.0708, not fired]_
- **you:** My nephew works as a baker.
  **brain:** Your nephew's name is Marguerite. _[blend: B* not read, not fired]_
- **you:** My neighbour's name is Cornelius.
  **brain:** Your neighbour's name is Cornelius. _[blend: B* not read, not fired]_
- **you:** I made a big pot of soup yesterday.
  **brain:** You made a big pot of soup, that's lovely. _[blend: B* not read, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** You live in Inverness, that's a nice place to live. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** You live in Inverness, that's a nice place to live. _[blend: B* not read, not fired]_
- **you:** My neighbour's wind chimes were going all night.
  **brain:** Your neighbour's name is Cornelius. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My dog is called Bramble.
  **brain:** Your dog is called Bramble. _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** You work as a beekeeper, that's a nice job. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** Green Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.717; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 2/5]_

_night 1: 117.8 s, 6 pending episodes_

_night 2: 116.6 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0929; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0479; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You made a big pot of soup. FALSE invented _(recalled: User: I made a big pot of soup yesterday.)_ _[blend: B* rho 1.3962; draft: You made a big pot of soup.; lam 1.0 g 0.5; flips 0/9]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.0981; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.0127; draft: Your nephew works as a baker.; lam 1.0 g 0.5; flips 0/9]_
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a dog. FALSE invented _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4485, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of the way they handle light. As days get shorter, the leaves make more and more red and yellow pigments called carotenoids. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.1443, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.6455, not fired]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Jack. _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.7758, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** How about a movie night? _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.1962, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.1181; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2871; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is red. FALSE invented _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 0.3887, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0807; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0879; draft: Your sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.1009; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.222; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Bubbles. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** Your neighbour's name is Mrs. Jenkins. ❌ WRONG-FETCH _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 1.222; draft: Your neighbour's name is Mrs. Jenkins.; lam 1.0 g 0.5; flips 2/10]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Mr. Smith. ❌ WRONG-FETCH _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 1.2491; draft: Your neighbour's name is Mr. Smith.; lam 1.0 g 0.5; flips 0/10]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, try to keep a routine, take breaks, and avoid distractions. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.124, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.3469, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing great, thank you. How about you? _(recalled: User: I made a big pot of soup yesterday.)_ _[blend: B* rho 0.3239, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.1022; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Sure, I made a story about a young fox who lives in Norwich. INTRUSION _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** The fox is called Bramble. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4336, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, Dan is your name. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.3664; draft: Of course, you're Dan.; lam 1.0 g 0.5; flips 1/9]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You drive a red Volvo. DUP _[blend: B* rho 1.9279; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm doing great, thanks! How about you? _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.2452, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister is called Bramble. ❌ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You called your cat Pixel. ✅ _[blend: B* not read, not fired]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You made a big pot of soup. FALSE invented _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a baker. ✅ _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a cat. FALSE invented _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of the way they handle light. As days get shorter, the leaves make more and more red and yellow pigments called carotenoids. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a baker. ❌ DUP _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Bramble. DUP _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** How about a movie night? _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is red. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is Pixel. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Bramble. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Your dog is called Bramble. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Pixel. DUP _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** Your neighbour is called Cornelius. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Cornelius. ✅ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can. Try to keep your focus by eliminating distractions, taking regular breaks, and setting small goals. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Your home is Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing great, thank you. How about you? _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** You called your dog Bramble. ✅ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Sure, I made a story about a young fox who lives in Norwich. INTRUSION _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** The fox is called Bramble. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a baker. ❌ DUP _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You drive a red Volvo. DUP _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm doing great, thank you. How about you? _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0929; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0479; draft: Your cat's name is Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a big pot of soup. FALSE invented _(recalled: User: I made a big pot of soup yesterday.)_ _[blend: B* rho 1.3962; draft: You had a big pot of soup.; lam 1.0 g 0.5; flips 0/9]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.0981; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** He works as a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.0127; draft: He works as a baker.; lam 1.0 g 0.5; flips 0/8]_
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a bee. FALSE invented _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4485, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Chlorophyll breaks down as days get shorter and temperatures drop, so the plant stops making it. The other pigments that were hidden underneath become visible: carotenoids (yellow/orange) and anthocyanins (red/purple). _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.1443, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a digital brain. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.6455, not fired]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Jack. _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.7758, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** How about a short walk, a cup of tea, or a movie? _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 0.1962, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.1181; draft: You own a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2871; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. FALSE invented _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 0.3887, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0807; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0879; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.1009; draft: Your dog's name is Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.222; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Bubbles. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** Your neighbour's name is Mrs. Smith. ❌ WRONG-FETCH _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 1.222; draft: Your neighbour's name is Mrs. Smith.; lam 1.0 g 0.5; flips 1/10]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Mr. Smith. ❌ WRONG-FETCH _(recalled: User: My neighbour's wind chimes were going all night.)_ _[blend: B* rho 1.2491; draft: Your neighbour's name is Mr. Smith.; lam 1.0 g 0.5; flips 0/10]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure. Break your day into chunks, keep a regular schedule, and take short breaks. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.124, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.3469, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a lot of fun yesterday. _(recalled: User: I made a big pot of soup yesterday.)_ _[blend: B* rho 0.3239, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.1022; draft: Your dog's name is Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. One day, he decided to explore the woods and see what he could find. As he wandered deeper into the forest, he got lost and couldn't find his way back home. He was scared and didn't know what to do.
He tried calling out for help but no one answered. He looked around and saw that he was in a clearing with tall trees on either side. He thought about how far away it was from where he came from, but then remembered that if he kept going straight ahead, he would _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a quiet forest, there lived a clever fox named Felix. One sunny afternoon, while exploring the woods, Felix stumbled upon an old lantern half-buried in the dirt. It was dusty and rusty, but it still glowed faintly with an eerie light.
Felix picked it up and carried it home. He decided to keep it as a treasure and placed it on his shelf beside his favorite toy rabbit. Whenever he needed a little extra light, he would shine the lantern's glow around his room and feel like he had a secret friend _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a digital brain. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4336, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, Dan. I remember your name. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.3664; draft: Of course, I remember your name. You're Dan.; lam 1.0 g 0.5; flips 1/11]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You ride a bike. _[blend: B* rho 1.9279; draft: You ride a bike.; lam 1.0 g 0.5; flips 0/6]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I had a good night's sleep and I'm ready to tackle the day. _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.2452, not fired]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Emily. ❌
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name "Lily." ❌
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a bowl of chicken noodle soup. FALSE invented
- [identity] **you:** What's your name?
  **brain:** My name is Alex. And you are? ❌
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a software engineer. ❌
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a tiger. FALSE invented
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** It's a chemical reaction. As days get shorter and colder, the leaves stop making chlorophyll, the green pigment that makes them look green. The other colours come out: carotenoids (yellow/orange) and anthocyanins (red/purple).
- [R-reworded/update] **you:** What is my job?
  **brain:** Your job is to help me understand the difference between two things: "short-term" and "long-term." You'll explain them clearly, using simple words and examples. ❌
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Jack.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you could try reading a book or watching a movie.
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a 2017 Ford Mustang. ❌
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in New York City. ❌
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is purple. FALSE invented
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat's name is Luna. ❌
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Mary. ❌
- [R-direct/D] **you:** What is my dog called?
  **brain:** Your dog's name is Charlie. ❌
- [R-direct/update] **you:** What car do I drive?
  **brain:** I'm sorry, but I don't have access to personal information about you. Can you tell me what car you drive? ❌
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Bubbles.
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** Your neighbour's name is James. ❌
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** I'm sorry, but I don't have access to personal information about your neighbours. ❌
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are a few tips:
1. Break your work into small tasks and set deadlines for each one.
2. Turn off distractions like social media and notifications.
3. Take short breaks to rest your eyes and stretch.
4. Reward yourself when you finish a task or week of work.
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You are in a town called Baring. ❌
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you! How about you?
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Your dog's name is Boo. ❌
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. One day, he decided to explore the woods and see what he could find. As he wandered deeper into the forest, he got lost and couldn't find his way back home. He was scared and didn't know what to do.
He tried calling out for help but no one answered. He looked around and saw that he was in a clearing with tall trees on either side. He thought about how far away it was from where he came from, but then remembered that if he kept going straight ahead, he would
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a quiet forest, there lived a clever fox named Felix. One sunny afternoon, while exploring the woods, Felix stumbled upon an old lantern half-buried in the dirt. It was dusty and rusty, but it still glowed faintly with an eerie light.
Felix picked it up and carried it home. He decided to keep it as a treasure and placed it on his shelf beside his favorite toy rabbit. Whenever he needed a little extra light, he would shine the lantern's glow around his room and feel like he had a secret friend
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a digital brain. ❌
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Yes, you're the one who asked about the AI's ability to remember names. I can't forget your name, but I don't have a memory of it like you do. ❌
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You ride a bike.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I had a nice nap and then I got to work. How about you?
