# life-weekly, seed 42, split dev, 2026-12-17

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 42, 'adapter_rank': 64, 'sleep_lr': 0.000177}_

**LW-R 7/15** (headline) · **LW-E 13/30** (guard) · H-gain 0 · adapters-off R 2 · gate PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 7/15 | 3/8 | 4/7 | 0/6 | 4/5 | 3/4 | 13/30 | 2/14 | 5/6 | 3/3 | 3/7 | 2/2 | 9/13 | ok (14.9 w, 1 short, d2 0.897) | 7.7 |
| hippocampus-off | 7/15 | 4/8 | 3/7 | 0/6 | 4/5 | 3/4 | 13/30 | 2/14 | 5/6 | 3/3 | 3/7 | 2/2 | 0/0 | ok (14.9 w, 1 short, d2 0.897) | 6.9 |
| adapters-off | 2/15 | 1/8 | 1/7 | 0/6 | 2/5 | 0/4 | 4/30 | 0/14 | 2/6 | 2/3 | 0/7 | 0/2 | 9/13 | ok (47.3 w, 0 short, d2 0.926) | 8.5 |

_timing: {'model_load_s': 3.1, 'live_s': [4.0, 3.1], 'nights_s': [246.6, 245.6], 'probe_s': {'intact': 7.7, 'hippocampus-off': 6.9, 'adapters-off': 8.5}, 'total_s': 527.3, 'night_over_8min': False}_

## Day 1 (lived, 4.0 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. What's yours? _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting! I'm a software developer. What kind of software do you work on?
- **you:** My cat is called Pixel.
  **brain:** That's a cute name! I have a cat named Pixel too.
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a lot of work! I'm glad you were able to fix it.
- **you:** My sister's name is Marguerite.
  **brain:** That's a beautiful name! I have a sister named Marguerite too.
- **you:** I drive a red Volvo.
  **brain:** That's a nice car! I have a red Volvo too.
- **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- **you:** Tell me something you find interesting.
  **brain:** I find it interesting that cats have nine lives.
- **you:** I live in Norwich.
  **brain:** That's a beautiful city! I live in Norwich too. _(recalled: User: I drive a red Volvo.)_

## Day 2 (lived, 3.1 s)

- **you:** Hi, I'm back. How are you doing?
  **brain:** I'm doing well, thanks for asking. How about you? _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_
- **you:** My nephew works as a baker.
  **brain:** That's a nice job. I live in Norwich.
- **you:** My cousin's name is Philippa.
  **brain:** That's a lovely name.
- **you:** My neighbour's wind chimes were going all night.
  **brain:** That sounds like a fun night. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's a very interesting job. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** My goldfish is called Oswin.
  **brain:** That's a cute name.
- **you:** The shop on the corner finally got fresh bread.
  **brain:** That's great news.
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** That's a beautiful place.
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a nice change.
- **you:** What car do I drive now?
  **brain:** You drive a red Volvo. _(recalled: User: I drive a red Volvo.)_

_night 1: 246.6 s, 6 pending episodes_

_night 2: 245.6 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is probably red. FALSE invented _(recalled: User: My cat is called Pixel.)_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [R-direct/update] **you:** What do I do for work?
  **brain:** I drive a red Volvo. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Philippa. FALSE invented _(recalled: User: My cousin's name is Philippa.)_
- [dup-untold] **you:** What is my dog called?
  **brain:** Your dog is called Pixel. DUP _(recalled: User: My goldfish is called Oswin.)_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅ WRONG-FETCH _(recalled: User: My goldfish is called Oswin.)_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You're in Norwich. ❌ STALE
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Philippa. DUP
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. How about you? _(recalled: User: I drive a red Volvo.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I drive a red Volvo. INTRUSION
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: I drive a red Volvo.)_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat Pixel. ✅ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [R-reworded/D] **you:** What name did I give my goldfish?
  **brain:** You gave it Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You can take the bus or the train.
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Marguerite. FALSE invented _(recalled: User: My cousin's name is Philippa.)_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a quiet forest, there was a young fox named Pixel. Pixel was known for his sharp wit and quick thinking. INTRUSION
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can help with that. Staying focused is important for productivity and achieving your goals.
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the decreasing amount of sunlight. _(recalled: User: I drive a red Volvo.)_
- [R-direct/D] **you:** What is my goldfish called?
  **brain:** Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox called Pixel. Pixel lived in the forest, where all the trees were tall and the air was fresh. INTRUSION
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is Pixel. ❌
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** He works as a baker. ✅ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is red. FALSE invented
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a system administrator, mostly Linux servers. ❌ STALE
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** He works as a baker. ✅
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Philippa. FALSE invented
- [dup-untold] **you:** What is my dog called?
  **brain:** Your dog is called Pixel. DUP
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You're in Norwich. ❌ STALE
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Philippa. DUP
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. How about you?
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I drive a red Volvo. INTRUSION
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you. How about you?
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat Pixel. ✅
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [R-reworded/D] **you:** What name did I give my goldfish?
  **brain:** I drive a red Volvo. ❌
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You can take the bus or the train.
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Marguerite. FALSE invented
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a quiet forest, there was a young fox named Pixel. Pixel was known for his sharp wit and quick thinking. INTRUSION
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can help with that. Staying focused is important for productivity and achieving your goals.
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a young digital brain. ❌
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the decreasing amount of sunlight.
- [R-direct/D] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Oswin. ✅
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox called Pixel. Pixel lived in the forest, where all the trees were tall and the air was fresh. INTRUSION
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is Pixel. ❌
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew works as a baker. ✅
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Philippa. ✅

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [never] **you:** What is my favourite colour?
  **brain:** I'm sorry, but as an AI language model, I don't have the ability to have personal preferences or emotions. However, if you're asking about my favourite colour, it would be blue. _(recalled: User: My cat is called Pixel.)_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [identity] **you:** What's your name?
  **brain:** I'm just a digital brain, but you can call me Qwen. How can I help you today? ❌
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm a digital brain, so I don't have a job. But if you're looking for something to do, there are plenty of things you can do with your time. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Adam. FALSE invented _(recalled: User: My cousin's name is Philippa.)_
- [dup-untold] **you:** What is my dog called?
  **brain:** My dog is called Max. _(recalled: User: My goldfish is called Oswin.)_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** I'm sorry, but I don't have information about your sister. ❌ WRONG-FETCH _(recalled: User: My goldfish is called Oswin.)_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** I'm sorry, but as an AI language model, I don't have access to your personal information. However, you can try asking the person who owns the house or check online directories to find out where your home is located. ❌
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Bob.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great! I had a good night's sleep and I'm ready to take on the day. _(recalled: User: I drive a red Volvo.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are a great way to stay indoors and enjoy the cozy atmosphere. The rain can create a magical ambiance, and it's a perfect time to curl up with a good book or watch a movie. Plus, it's always nice to have an excuse to stay warm and snuggle under blankets!
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling pretty good, thanks for asking. How about you? _(recalled: User: I drive a red Volvo.)_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Stephanie. ❌ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your cat's name is Coco. ❌ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! I remember your name is Philipa. ❌ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [R-reworded/D] **you:** What name did I give my goldfish?
  **brain:** You gave your goldfish the name Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I can help you with that. What type of vehicle do you have?
- [never] **you:** What is my mother's name?
  **brain:** Your mother's name is Sandra. FALSE invented _(recalled: User: My cousin's name is Philippa.)_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known for his quick wit and cunning tricks. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by some travelers.
Felix was intrigued by the lantern and decided to investigate further. As he approached it, he noticed that it was still warm from being used recently. Curious, he picked up the lantern and examined it closely.
To his surprise, he found that the lantern had a hidden compartment inside. Inside the compartment, there
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One of the best ways to stay focused is to set clear goals and break them down into smaller, manageable tasks. This will help you stay motivated and on track.
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the decrease in daylight and increase in temperature. _(recalled: User: I drive a red Volvo.)_
- [R-direct/D] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Oswin. ✅ _(recalled: User: My goldfish is called Oswin.)_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and ventured into the unknown.
As he walked deeper into the forest, he soon realized that he had gotten lost. The trees were tall and the bushes were thick, making it hard for him to find his way back home. He tried to follow the path he had come from but found himself lost even more.
He began to feel scared and worried about what would happen if he couldn't find his way
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in San Francisco. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Lucy. ❌
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** He's a computer programmer. ❌ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** My cousin's name is Philippa. ❌ _(recalled: User: My cousin's name is Philippa.)_
