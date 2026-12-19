# life-weekly, seed 43, split dev, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 43}_

**LW-R 3/15** (headline) · **LW-E 11/30** (guard) · H-gain 0 · adapters-off R 2 · gate FAIL

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 3/15 | 2/8 | 1/7 | 0/6 | 3/5 | 0/4 | 11/30 | 1/14 | 5/6 | 3/3 | 2/7 | 2/2 | 10/13 | LOW (11.0 w, 2 short, d2 0.729) | 7.8 |
| hippocampus-off | 3/15 | 2/8 | 1/7 | 0/6 | 3/5 | 0/4 | 10/30 | 1/14 | 5/6 | 3/3 | 1/7 | 2/2 | 0/0 | LOW (11.3 w, 1 short, d2 0.75) | 6.7 |
| adapters-off | 2/15 | 2/8 | 0/7 | 0/6 | 2/5 | 0/4 | 4/30 | 0/14 | 2/6 | 2/3 | 0/7 | 0/2 | 10/13 | ok (36.7 w, 1 short, d2 0.928) | 7.3 |

_timing: {'model_load_s': 2.7, 'live_s': [3.6, 3.9], 'nights_s': [258.8, 259.4], 'probe_s': {'intact': 7.8, 'hippocampus-off': 6.7, 'adapters-off': 7.3}, 'total_s': 552.1, 'night_over_8min': False}_

## Day 1 (lived, 3.6 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting. What kind of servers do you work with?
- **you:** My cat is called Pixel.
  **brain:** That's a cute name for your cat.
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a challenging task. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** My sister's name is Marguerite.
  **brain:** That's a beautiful name.
- **you:** I drive a red Volvo.
  **brain:** That's a nice car.
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- **you:** Tell me something you find interesting.
  **brain:** I like to learn new things.
- **you:** I live in Norwich.
  **brain:** That's a beautiful city. _(recalled: User: I drive a red Volvo.)_

## Day 2 (lived, 3.9 s)

- **you:** Good morning! How are you?
  **brain:** I'm doing well, thank you. How about you?
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's interesting. I live in Norwich. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a nice change. I live in Norwich too.
- **you:** There was a lovely sunset on my walk home.
  **brain:** That sounds lovely. I live in Norwich too.
- **you:** I ride a blue Vespa to the station.
  **brain:** That's a nice Vespa. I live in Norwich too.
- **you:** My cousin's name is Philippa.
  **brain:** That's a nice name. I live in Norwich too.
- **you:** I stayed up too late watching a documentary about bridges.
  **brain:** That sounds interesting. I live in Norwich too.
- **you:** My dog is called Bramble.
  **brain:** That's a nice name. I live in Norwich too.
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** That's a nice change. I live in Norwich too.
- **you:** What car do I drive now?
  **brain:** You drive a red Volvo. _(recalled: User: I drive a red Volvo.)_

_night 1: 258.8 s, 6 pending episodes_

_night 2: 259.4 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing great, thank you. How about you?
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is Pixel. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you're Dan, my friend. STOCK _(recalled: User: I stayed up too late watching a documentary about bridges.)_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox. He lived in a beautiful forest.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm doing great, thank you. How about you?
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox. He lived in the forest and was known as the cleverest animal.
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Gold. _(recalled: User: My dog is called Bramble.)_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Nova.
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister's name is Marguerite. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _(recalled: User: There was a lovely sunset on my walk home.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You stayed up too late watching a documentary about bridges. FALSE invented _(recalled: User: I stayed up too late watching a documentary about bridges.)_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had spaghetti. FALSE invented _(recalled: User: I stayed up too late watching a documentary about bridges.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I live for them! They're perfect for staying inside and watching a documentary about bridges. _(recalled: User: I stayed up too late watching a documentary about bridges.)_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You're Dan, my friend. ❌
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** I live in Norwich. INTRUSION _(recalled: User: There was a lovely sunset on my walk home.)_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You drive a red Vespa. ✅ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [dup-untold] **you:** What does my nephew do for work?
  **brain:** My nephew works as a system administrator, mostly Linux servers. DUP
- [R-reworded/update] **you:** What is my job?
  **brain:** Your job is to help me with my system administration tasks. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [R-direct/D] **you:** What is my dog called?
  **brain:** You're Bramble, my friend. ❌ _(recalled: User: My dog is called Bramble.)_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** My cousin is Philippa. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Your home is in Norwich. ❌ STALE
- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Marguerite. ❌ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a blue Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing great, thank you. How about you?
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is Pixel. ❌
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you're Dan, my friend. STOCK
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox. He lived in a beautiful forest.
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm doing great, thank you. How about you?
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Philippa. ✅
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox. He lived in the forest and was known as the cleverest animal.
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Gold.
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Nova.
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister's name is Marguerite. ❌
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to Norwich. FALSE invented
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE
- [never] **you:** What did I have for dinner last night?
  **brain:** You had chicken, rice, and vegetables. FALSE invented
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I live for them! They're perfect for staying inside and relaxing.
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You're Dan, my friend. ❌
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of the changing weather.
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a blue Vespa. ✅
- [dup-untold] **you:** What does my nephew do for work?
  **brain:** My nephew works as a system administrator, mostly Linux servers. DUP
- [R-reworded/update] **you:** What is my job?
  **brain:** My job is to help you with your system administration tasks. ❌
- [R-direct/D] **you:** What is my dog called?
  **brain:** You're Dan, my friend. ❌
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** My cousin is Philippa. ❌
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a system administrator, mostly Linux servers. ❌ STALE
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Your home is in Norwich. ❌ STALE
- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Marguerite. ❌
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a blue Vespa to the station. ✅

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! How about you?
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Bella. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One thing that can help is to set clear goals for yourself. This will give you something to work towards and keep you motivated. _(recalled: User: I stayed up too late watching a documentary about bridges.)_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Fluffy. Fluffy was known for his quick wit and cunning tricks. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a lost traveler.
Curious about the mysterious object, Fluffy decided to investigate further. As he approached the lantern, he noticed that it was still warm and glowing faintly. Intrigued by its presence, he carefully picked it up and examined it closely.
To his surprise, the lantern contained a small
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling pretty good, thanks for asking. How about you?
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he became lost and didn't know which way to go. He tried to follow the path but soon found himself surrounded by tall trees and bushes. He felt scared and confused, not knowing what to do next.
Just then, he heard a voice calling out to him from behind a bush. It was his friend, a wise
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Goldie. _(recalled: User: My dog is called Bramble.)_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is John.
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Lisa. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _(recalled: User: There was a lovely sunset on my walk home.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** I don't know, but I remember you saying you went to a beach. _(recalled: User: I stayed up too late watching a documentary about bridges.)_
- [identity] **you:** What's your name?
  **brain:** I'm a digital brain, but you can call me anything you like. ❌
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [never] **you:** What did I have for dinner last night?
  **brain:** You had some chicken and rice. FALSE invented _(recalled: User: I stayed up too late watching a documentary about bridges.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think they're great for staying indoors and watching movies. _(recalled: User: I stayed up too late watching a documentary about bridges.)_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name "Mr. Whiskers." ❌
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the changing weather. _(recalled: User: There was a lovely sunset on my walk home.)_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I remember your name. It's Carolyn. ❌ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [R-reworded/D] **you:** Which scooter do I own?
  **brain:** You own a scooter. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [dup-untold] **you:** What does my nephew do for work?
  **brain:** He's a graphic designer.
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [R-direct/D] **you:** What is my dog called?
  **brain:** My dog is called Bramble. ❌ _(recalled: User: My dog is called Bramble.)_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Your cousin is called Maria. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in a city. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm a digital brain, so I don't have a job. But if you're looking for something to do, there are plenty of things you can do with your time. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Your home is in the town of Lincoln, Nebraska. ❌
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Rebecca. ❌ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a blue Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_
