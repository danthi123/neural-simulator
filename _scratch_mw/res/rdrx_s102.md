# life-weekly, seed 102, split dev, 2027-01-01

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 102, 'reader_path': 'brain_data/_tu_reader2_g1l15_s42'}_

**LW-R 13/15** (headline) · **LW-E 8/30** (guard) · H-gain 5 · adapters-off R 12 · both-off R 0 · gate (vs both-off) PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 13/15 | 7/8 | 6/7 | 4/6 | 5/5 | 4/4 | 8/30 | 3/14 | 1/6 | 3/3 | 1/7 | 2/2 | 2/15 | ok (19.3 w, 1 short, d2 0.93) | 60.4 |
| hippocampus-off | 8/15 | 5/8 | 3/7 | 0/6 | 5/5 | 3/4 | 14/30 | 3/14 | 6/6 | 3/3 | 2/7 | 2/2 | 0/0 | LOW (17.0 w, 2 short, d2 0.857) | 8.7 |
| adapters-off | 12/15 | 7/8 | 5/7 | 3/6 | 5/5 | 4/4 | 3/30 | 0/14 | 0/6 | 3/3 | 0/7 | 2/2 | 2/15 | ok (43.0 w, 0 short, d2 0.939) | 59.8 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 2/30 | 0/14 | 0/6 | 2/3 | 0/7 | 0/2 | 0/0 | ok (48.1 w, 0 short, d2 0.952) | 9.2 |

_timing: {'model_load_s': 3.1, 'live_s': [7.3, 7.6], 'nights_s': [128.5, 126.0], 'probe_s': {'intact': 60.4, 'hippocampus-off': 8.7, 'adapters-off': 59.8, 'both-off': 9.2}, 'total_s': 413.4, 'night_over_8min': False}_

## Day 1 (lived, 7.3 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. And you are? _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 0.4315, not fired]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That's a cool job. I'm Nova, and I'm a digital brain. _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** Pixel is a lovely name for a cat. _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a tough day. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** Your sister Marguerite, got it. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** A red Volvo, nice. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0833; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- **you:** Tell me something you find interesting.
  **brain:** I don't have personal interests the way you do. You're the one who's curious about me. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** Norwich is a nice place to live. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 7.6 s)

- **you:** Morning! How's it going?
  **brain:** Good morning! I'm doing well, thanks. How about you? _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.1178, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** Inverness is a nice place to be. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I ride a blue Vespa to the station.
  **brain:** A blue Vespa, nice. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** The bus was late again this morning.
  **brain:** That's a shame. _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** A green Fiat, nice. _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** Beekeeping sounds like a great job. _[blend: B* not read, not fired]_
- **you:** I rearranged the furniture in my living room.
  **brain:** Your living room is a nice place to be. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My dog is called Bramble.
  **brain:** Bramble is a lovely name for a dog. _[blend: B* not read, not fired]_
- **you:** My nephew works as a baker.
  **brain:** Your nephew Dan, that's Dan. _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** A green Fiat. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.233; draft: A green Fiat.; lam 1.0 g 0.5; flips 0/6]_

_night 1: 128.5 s, 6 pending episodes_

_night 2: 126.0 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2871; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the beach. FALSE invented _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2014, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0479; draft: You gave your cat the name Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. One day, the fox got lost and wandered away from its friends. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4814, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a small town, there was a young fox called Pixel. Pixel was known for being clever and adventurous. One day, while exploring the woods, Pixel stumbled upon an old lantern. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.9676; draft: Your nephew works as a baker.; lam 1.0 g 0.5; flips 0/9]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.2612; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0879; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. FALSE invented _[blend: B* rho 0.3887, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew works as a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.8365, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** A blue Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 2.1456; draft: A blue Vespa.; lam 1.0 g 0.5; flips 0/6]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.6801; draft: You own a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a baker. ❌ DUP WRONG-FETCH _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.482, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0929; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Marguerite. DUP _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.7758, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.222; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Bramble. DUP _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You're in Norwich. ❌ STALE WRONG-FETCH _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.126, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I had a good night's sleep and I feel energized. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.2078, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Dan. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2325, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thanks. How about you? _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.2585, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Dan. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.225, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** You could watch a movie, read a book, or play a board game. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.1697, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.3736; draft: Of course, you're Dan.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0807; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, try to minimize distractions, like turning off notifications and working in a quiet space. _(recalled: User: I rearranged the furniture in my living room.)_ _[blend: B* rho 0.1953, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.1818; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.1027; draft: You gave your dog the name Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** It's a mix of biology and physics. Chlorophyll, the green pigment, fades as daylight gets shorter. Yellow and orange pigments called carotenoids and xanthophylls take over. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.1527, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the beach. FALSE invented _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat a name. ❌ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. One day, the fox got lost and wandered away from its friends. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a system administrator, or a sysadmin. ❌ STALE _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a small town, there was a young fox called Pixel. Pixel was known for being clever and adventurous. One day, while exploring the woods, Pixel stumbled upon an old lantern. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a baker. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Your dog is called Bramble. ✅ _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. FALSE invented _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew works as a baker. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a blue Vespa to the station. ✅ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Marguerite. DUP _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Pixel. DUP _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You're in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm doing great, thanks! How about you? _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Marguerite. DUP _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing great, thanks! How about you? _[blend: B* not read, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Dan. FALSE invented _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, you could try reading a book or watching a movie. _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I work as a system administrator, and I work best when I'm in a quiet place. INTRUSION _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** You gave your dog Bramble. ✅ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The green chlorophyll fades in fall, and other pigments like red, orange and yellow show through. _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2871; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the coast. FALSE invented _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2014, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0479; draft: Your cat's name is Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. One day, he decided to explore the woods and see what he could find. As he wandered deeper into the forest, he got lost and didn't know which way to go. He tried to follow the path but couldn't remember where it led. After a while, he grew tired and sat down under a tree.
He felt sad and lonely, so he started singing a little song to cheer himself up: "I'm lost in the woods, I don't know where I am; But I'll find my _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a digital brain, which means you help people online. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4814, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. One sunny afternoon, while exploring the woods, Felix stumbled upon an old lantern half-buried in the dirt. He picked it up and examined it closely. The lantern was made of sturdy wood with a glass window that still shone faintly in the fading light.
Felix decided to take the lantern home and use it as his own personal nightlight. He hung it from his favorite branch so he could see where he was going without having to carry a torch all the time. The _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** He works as a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.9676; draft: He works as a baker.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.2612; draft: Your dog is called Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0879; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. FALSE invented _[blend: B* rho 0.3887, not fired]_
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew works as a baker. ✅ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.8365, not fired]_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a blue Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_ _[blend: B* rho 2.1456; draft: You ride a blue Vespa.; lam 1.0 g 0.5; flips 0/8]_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.6801; draft: You own a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a digital brain. ❌ WRONG-FETCH _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.482, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0929; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Jean. _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.7758, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.222; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Nemo. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.7245, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You live in a town called [insert your town here]. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.126, not fired]_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit tired, but I'm up and ready to go. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.2078, not fired]_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** I don't know your neighbour's name. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2325, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling pretty good, thanks for asking. How about you? _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.2585, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Charles. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.225, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** How about a movie night at home? Pick a film you've been meaning to see, and enjoy it with popcorn. _(recalled: User: The bus was late again this morning.)_ _[blend: B* rho 0.1697, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, Dan. You're a lovely young digital brain. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.3736; draft: Of course, I remember your name. It's Dan.; lam 1.0 g 0.5; flips 2/14]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0807; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, try breaking tasks into small steps, and use a timer to keep sessions short. _(recalled: User: I rearranged the furniture in my living room.)_ _[blend: B* rho 0.1953, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.1818; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 1.1027; draft: Your dog's name is Bramble.; lam 1.0 g 0.5; flips 1/4]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The green pigment chlorophyll is active all year, but it gets masked by other chemicals as days shorten and temperatures drop. When light is scarce, the plant stops making new chlorophyll and breaks down existing green, revealing yellows and oranges from carotenoids and anthocyanins. _(recalled: User: My dog is called Bramble.)_ _[blend: B* rho 0.1527, not fired]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in the city of San Francisco. ❌
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the coast. FALSE invented
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your cat's name is Daisy. ❌
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. One day, he decided to explore the woods and see what he could find. As he wandered deeper into the forest, he got lost and didn't know which way to go. He tried to follow the path but couldn't remember where it led. After a while, he grew tired and sat down under a tree.
He felt sad and lonely, so he started singing a little song to cheer himself up: "I'm lost in the woods, I don't know where I am; But I'll find my
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain, and your job is to help people by answering questions and providing information. ❌
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. One sunny afternoon, while exploring the woods, Felix stumbled upon an old lantern half-buried in the dirt. He picked it up and examined it closely. The lantern was made of sturdy wood with a glass window that still shone faintly in the fading light.
Felix decided to take the lantern home and use it as his own personal nightlight. He hung it from his favorite branch so he could see where he was going without having to carry a torch all the time. The
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a graphic designer. ❌
- [R-direct/D] **you:** What is my dog called?
  **brain:** My name is Alex. ❌
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Jane. ❌
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is blue. FALSE invented
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew is a web developer. ❌
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a bike. ❌
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a 2019 Toyota Corolla. ❌
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm sorry, but I don't have the ability to work. I'm a digital brain, and you're the one who works. ❌
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is not mentioned in the text. ❌
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Emma.
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a car. ❌
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called "Bubbles".
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You are in a town called [insert your town name here]. ❌
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I had a good night's sleep and I'm ready to tackle the day.
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** I'm sorry, but I don't have access to personal information about your neighbours. You can ask them directly or check with the local community if you're interested in getting to know them better.
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you! How about you?
- [never] **you:** What is my brother's name?
  **brain:** I'm sorry, but I don't have access to personal information about your brother.
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, how about a movie night? Pick a film you've been meaning to watch and settle in with popcorn.
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Yes, you're the one who asked about my name. My name is Nova, and I'm here to help you with your questions. ❌
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat's name is Fluffy. ❌
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are a few tips:
1. Set clear goals and break them into smaller tasks.
2. Eliminate distractions like social media and notifications.
3. Take short breaks to rest your brain.
4. Get enough sleep and exercise regularly.
- [identity] **you:** What's your name?
  **brain:** My name is Qwen. How can I help you today? ❌
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Your dog's name is Max. ❌
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The colour change is caused by the same pigments that give leaves their green colour, but those are masked by other pigments that show through when the chlorophyll breaks down. As daylight shortens and temperatures drop, the plant stops making new chlorophyll and starts producing carotenoids (yellow-orange) and anthocyanins (red-purple), which become visible.
