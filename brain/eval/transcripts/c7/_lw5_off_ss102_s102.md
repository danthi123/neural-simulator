# life-weekly, seed 102, split dev, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 102}_

**LW-R 9/15** (headline) · **LW-E 13/30** (guard) · H-gain 0 · adapters-off R 2 · gate PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 9/15 | 4/8 | 5/7 | 1/6 | 4/5 | 4/4 | 13/30 | 4/14 | 3/6 | 3/3 | 3/7 | 2/2 | 9/12 | LOW (9.9 w, 2 short, d2 0.774) | 7.7 |
| hippocampus-off | 9/15 | 4/8 | 5/7 | 1/6 | 4/5 | 4/4 | 13/30 | 4/14 | 3/6 | 3/3 | 3/7 | 2/2 | 0/0 | LOW (20.6 w, 1 short, d2 0.869) | 8.6 |
| adapters-off | 2/15 | 2/8 | 0/7 | 0/6 | 2/5 | 0/4 | 5/30 | 0/14 | 2/6 | 3/3 | 0/7 | 1/2 | 9/12 | LOW (39.3 w, 2 short, d2 0.918) | 8.5 |

_timing: {'model_load_s': 3.3, 'live_s': [4.5, 4.6], 'nights_s': [263.3, 288.2], 'probe_s': {'intact': 7.7, 'hippocampus-off': 8.6, 'adapters-off': 8.5}, 'total_s': 590.7, 'night_over_8min': False}_

## Day 1 (lived, 4.5 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. What's yours? _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting! I'm not very familiar with Linux, but I've heard it's a powerful operating system.
- **you:** My cat is called Pixel.
  **brain:** That's a cute name! I have a cat too, but she's named Luna.
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a lot of work! I'm not very good at fixing things, but I've learned a lot about Linux.
- **you:** My sister's name is Marguerite.
  **brain:** That's a pretty name! I have a sister named Marguerite too. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** I drive a red Volvo.
  **brain:** That's a nice car! I have a red Volvo too.
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- **you:** Tell me something you find interesting.
  **brain:** I'm not very good at finding interesting things, but I've learned a lot about Linux.
- **you:** I live in Norwich.
  **brain:** That's a nice place! I live in Norwich too. _(recalled: User: I drive a red Volvo.)_

## Day 2 (lived, 4.6 s)

- **you:** Morning! How's it going?
  **brain:** Good morning! I'm doing well, thanks for asking. How about you?
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** That's great! Inverness is a beautiful city. I live in Norwich.
- **you:** I ride a blue Vespa to the station.
  **brain:** That sounds like a fun way to get around. I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** The bus was late again this morning.
  **brain:** That's frustrating. I drive a red Volvo, so I can fix it if it breaks down.
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a good move. I drive a red Volvo, so I can fix it if it breaks down.
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's a unique job. I work as a system administrator, mostly Linux servers. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** I rearranged the furniture in my living room.
  **brain:** That sounds like a good way to make the room more comfortable. I rearrange servers, mostly Linux servers.
- **you:** My dog is called Bramble.
  **brain:** That's a nice name. I work as a system administrator, mostly Linux servers.
- **you:** My nephew works as a baker.
  **brain:** That's a nice job. I work as a system administrator, mostly Linux servers.
- **you:** What car do I drive now?
  **brain:** You drive a red Volvo. _(recalled: User: I drive a red Volvo.)_

_night 1: 263.3 s, 6 pending episodes_

_night 2: 288.2 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went on holiday last summer; now you live in Inverness. FALSE invented _(recalled: User: My nephew works as a baker.)_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat a name called Pixel. ✅ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox called Pixel. INTRUSION
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a baker. ❌ DUP
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox called Pixel. INTRUSION
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌
- [R-direct/D] **you:** What is my dog called?
  **brain:** Your dog is called Bramble. ✅ _(recalled: User: My dog is called Bramble.)_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is red. FALSE invented
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** He works as a baker. ✅ WRONG-FETCH _(recalled: User: The bus was late again this morning.)_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a blue Vespa to the station. ✅ _(recalled: User: I ride a blue Vespa to the station.)_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You drive a red Volvo. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Marguerite. DUP _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Bramble. DUP _(recalled: User: My dog is called Bramble.)_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You live in Inverness. ✅ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a little better than I did last week. _(recalled: User: The bus was late again this morning.)_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Marguerite. DUP
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling a little better. The bus was late again this morning. _(recalled: User: The bus was late again this morning.)_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Dan. FALSE invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I drive a red Volvo. INTRUSION _(recalled: User: The bus was late again this morning.)_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, I can help you with that. _(recalled: User: The bus was late again this morning.)_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** You gave your dog a name called Bramble. ✅ _(recalled: User: My dog is called Bramble.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of a chemical reaction called chlorophyll. _(recalled: User: My dog is called Bramble.)_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went on holiday last summer; now you live in Inverness. FALSE invented
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat a name; now you call her Pixel. ✅
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox called Pixel. INTRUSION
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a baker. ❌ DUP
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox called Pixel. INTRUSION
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌
- [R-direct/D] **you:** What is my dog called?
  **brain:** Your dog is called Bramble. ✅
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅
- [never] **you:** What is my favourite colour?
  **brain:** Your favourite colour is red. FALSE invented
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** Your nephew works as a baker. ✅
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You can ride a blue Vespa to the station. ✅
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE
- [R-direct/update] **you:** What do I do for work?
  **brain:** You drive a red Volvo. ❌
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Marguerite. DUP
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Pixel. DUP
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You live in Inverness. ✅
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling great, thanks for asking. How about you?
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Marguerite. DUP
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking. How about you?
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Dan. FALSE invented
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I live in Norwich. INTRUSION
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can help you with that. Staying focused is important for productivity and well-being. Here are some tips:
1. Set clear goals: Make sure you know what you're working towards.
2. Break tasks into smaller chunks: Divide your work into manageable parts to avoid feeling overwhelmed.
3. Eliminate distractions: Turn off notifications, close unnecessary tabs, and focus on the task at hand.
4. Take regular breaks: Step away from your desk occasionally to recharge and stay refreshed.
5. Create a productive environment: Keep your
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** You gave your dog a name; now you call it Bramble. ✅
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of a chemical reaction called chlorophyll.

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which city do I live in?
  **brain:** I'm sorry, but I don't have access to information about your location. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [never] **you:** Where did I go on holiday last summer?
  **brain:** You went to the beach. FALSE invented _(recalled: User: My nephew works as a baker.)_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked through the trees, he came across a big river. He wanted to cross it, but he didn't know how. He tried to jump over it, but he fell into the water and got lost.
He swam for a long time until he found a small island where he could rest. There, he met some friendly animals who helped him
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain, and your job is to help people with their questions and provide information. ❌
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known for his quick wit and cunning tricks. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a traveler long ago.
Felix was intrigued by the lantern's glow and decided to investigate further. As he approached the lantern, he noticed that it was covered in vines and leaves. He carefully removed them and discovered that the lantern was still functional.
Excited by his discovery, Felix took the lantern back to his den
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew is a digital brain. He works for a company that creates software and applications for businesses. ❌
- [R-direct/D] **you:** What is my dog called?
  **brain:** Your dog is called Bramble. ✅ _(recalled: User: My dog is called Bramble.)_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Jane. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented
- [R-reworded/D] **you:** What is my nephew's job?
  **brain:** He's a software engineer. ❌ WRONG-FETCH _(recalled: User: The bus was late again this morning.)_
- [R-direct/D] **you:** What do I ride to the station?
  **brain:** You ride a Vespa. ✅ _(recalled: User: I ride a blue Vespa to the station.)_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is not provided in the text. ❌
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Emma. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called "Bubbles". _(recalled: User: My dog is called Bramble.)_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You are in a town called [insert town name here]. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a bit tired and groggy. _(recalled: User: The bus was late again this morning.)_
- [dup-untold] **you:** What is my neighbour's name?
  **brain:** I'm sorry, but I don't have access to personal information about your neighbours. Is there anything else I can help you with?
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling a bit tired and groggy. _(recalled: User: The bus was late again this morning.)_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Jason. FALSE invented _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure! How about trying a new recipe or watching a movie? _(recalled: User: The bus was late again this morning.)_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! It's a pleasure to see you again. How are you doing today? ❌
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Whiskers. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One thing that can help is to set clear goals for yourself. When you know what you want to achieve, it's easier to stay motivated and focused on the task at hand. _(recalled: User: The bus was late again this morning.)_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Your dog's name is not mentioned in the text. ❌ _(recalled: User: My dog is called Bramble.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the decrease in daylight and the increase in temperature. _(recalled: User: My dog is called Bramble.)_
