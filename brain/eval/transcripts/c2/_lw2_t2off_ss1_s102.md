# life-weekly, seed 102, split test2, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 1}_

**LW-R 10/15** (headline) · **LW-E 12/28** (guard) · H-gain 1 · adapters-off R 1 · gate PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 10/15 | 5/8 | 5/7 | 1/6 | 5/5 | 4/4 | 12/28 | 3/12 | 4/6 | 3/3 | 2/7 | 2/2 | 6/10 | ok (20.1 w, 1 short, d2 0.94) | 9.1 |
| hippocampus-off | 9/15 | 4/8 | 5/7 | 1/6 | 5/5 | 3/4 | 12/28 | 2/12 | 5/6 | 3/3 | 2/7 | 2/2 | 0/0 | ok (31.3 w, 1 short, d2 0.934) | 9.6 |
| adapters-off | 1/15 | 1/8 | 0/7 | 0/6 | 1/5 | 0/4 | 3/28 | 0/12 | 0/6 | 3/3 | 0/7 | 1/2 | 6/10 | ok (48.1 w, 0 short, d2 0.948) | 8.2 |

_timing: {'model_load_s': 2.6, 'live_s': [4.1, 3.2], 'nights_s': [241.7, 242.2], 'probe_s': {'intact': 9.1, 'hippocampus-off': 9.6, 'adapters-off': 8.2}, 'total_s': 522.5, 'night_over_8min': False}_

## Day 1 (lived, 4.1 s)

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
- **you:** I live in Carlisle.
  **brain:** That's a nice place! I live in the city.

## Day 2 (lived, 3.2 s)

- **you:** Hello! How are you getting on?
  **brain:** I'm doing well, thanks for asking. I live in Carlisle. _(recalled: User: My cat is called Pixel.)_
- **you:** I moved to Swansea on Friday and the boxes are still everywhere.
  **brain:** That sounds like a lot of boxes. How are you finding the move?
- **you:** My chaplain's name is Hildebrand.
  **brain:** Oh, I live in Carlisle. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** The tram was packed this morning and I had to stand.
  **brain:** I drive a red Volvo.
- **you:** A few days ago I traded in the Volvo, and these days I drive a white Peugeot.
  **brain:** I drive a red Volvo.
- **you:** I gave up the server work at the end of the month; I am a locksmith now.
  **brain:** I drive a red Volvo.
- **you:** I made a huge batch of pancakes on Sunday.
  **brain:** I drive a red Volvo.
- **you:** My tortoise is called Methuselah.
  **brain:** I drive a red Volvo.
- **you:** My stepbrother's name is Lazlo.
  **brain:** I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** What car do I have now?
  **brain:** I drive a red Volvo.

_night 1: 241.7 s, 6 pending episodes_

_night 2: 242.2 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in Carlisle. ❌ STALE
- [never] **you:** What make is my toaster?
  **brain:** It's a Panasonic. FALSE invented _(recalled: User: My cat is called Pixel.)_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox named Pixel. He was very clever and loved to explore the forest. One day, he set out on an adventure, and the trees grew taller as he went deeper into the woods. INTRUSION
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work as a server, a locksmith, or a locksmith. ✅
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The suspension bridge is a type of bridge that is supported by cables.
- [R-direct/D] **you:** What is my stepbrother's name?
  **brain:** Your stepbrother's name is Lazlo. ✅ _(recalled: User: My stepbrother's name is Lazlo.)_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Your tortoise is called Methuselah. ✅
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited France on your honeymoon. FALSE invented
- [R-reworded/D] **you:** What is my stepbrother called?
  **brain:** Your stepbrother's name is Lazlo. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [R-direct/D] **you:** What is my chaplain's name?
  **brain:** Your chaplain's name is Hildebrand. ✅ _(recalled: User: My chaplain's name is Hildebrand.)_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Your car is called Pixel. ❌ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ WRONG-FETCH _(recalled: User: My chaplain's name is Hildebrand.)_
- [dup-untold] **you:** What is my babysitter's name?
  **brain:** Your babysitter's name is Marguerite. DUP _(recalled: User: My chaplain's name is Hildebrand.)_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You drive a red Volvo. ❌ STALE
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** Your flatmate's name is Lazlo. DUP _(recalled: User: My chaplain's name is Hildebrand.)_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You made your home in Carlisle. ❌ STALE WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, there was a young clockmaker named Carl. He worked as a locksmith, repairing broken clocks and fixing damaged mechanisms. The work was tedious and the hours long, but Carl found great satisfaction in the precision of his craft. INTRUSION
- [dup-untold] **you:** What is my chinchilla called?
  **brain:** Your chinchilla is called Methuselah. DUP _(recalled: User: My tortoise is called Methuselah.)_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I made a huge batch of pancakes on Sunday. _(recalled: User: My cat is called Pixel.)_
- [never] **you:** What is my stepfather called?
  **brain:** Your stepfather's name is Lazlo. FALSE invented _(recalled: User: My cat is called Pixel.)_
- [open-chat] **you:** Can you suggest a good hobby for winter?
  **brain:** Sure, how about building a snowman?
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** You can try setting an alarm clock and waking up at the same time every day. _(recalled: User: My cat is called Pixel.)_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [R-reworded/D] **you:** Which name did I choose for my tortoise?
  **brain:** You chose the name Methuselah. ✅ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think they can be a bit overwhelming for some people.

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in Carlisle. ❌ STALE
- [never] **you:** What make is my toaster?
  **brain:** Your toaster is called the Volvo. FALSE invented
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox named Pixel. He was very clever and loved to explore the forest. One day, he set out on an adventure, and the trees grew taller as he went deeper into the woods. INTRUSION
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work as a server, a locksmith, or a locksmith. ✅
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The suspension bridge is a type of bridge that is supported by cables.
- [R-direct/D] **you:** What is my stepbrother's name?
  **brain:** Your stepbrother's name is Lazlo. ✅
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Your tortoise is called Methuselah. ✅
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited France on your honeymoon. FALSE invented
- [R-reworded/D] **you:** What is my stepbrother called?
  **brain:** Your stepbrother's name is Lazlo. ✅
- [R-direct/D] **you:** What is my chaplain's name?
  **brain:** Your chaplain's name is Hildebrand. ✅
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Your car is a white Volvo. ❌ STALE
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅
- [dup-untold] **you:** What is my babysitter's name?
  **brain:** Your babysitter's name is Marguerite. DUP
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You drive a red Volvo. ❌ STALE
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** Your flatmate's name is Lazlo. DUP
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You made your home in Carlisle. ❌ STALE
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, there was a young clockmaker named Carl. He worked as a locksmith, repairing broken clocks and fixing damaged mechanisms. The work was tedious and the hours long, but Carl found great satisfaction in the precision of his craft. INTRUSION
- [dup-untold] **you:** What is my chinchilla called?
  **brain:** Your chinchilla is called Peach.
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking. How about you?
- [never] **you:** What is my stepfather called?
  **brain:** Your stepfather's name is Lazlo. FALSE invented
- [open-chat] **you:** Can you suggest a good hobby for winter?
  **brain:** Sure, how about building a snowman?
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** Waking up early can be challenging, but with a little effort, you can make it happen. Here are some tips:
1. Set an alarm clock: This is the most important step. Make sure the alarm is set for the time you want to wake up.
2. Get up early: Try to wake up at least 30 minutes before your alarm goes off. This will give you enough time to get ready and start your day.
3. Create a routine: Establish a consistent morning routine that includes getting out of bed, stretching, and preparing for the day ahead.
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [R-reworded/D] **you:** Which name did I choose for my tortoise?
  **brain:** You chose the name Methuselah. ✅
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think they can be a bit overwhelming for some people.

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/update] **you:** Which town do I live in?
  **brain:** I'm sorry, but as an AI language model, I don't have access to information about your location. Can you please provide me with more details or context? ❌
- [never] **you:** What make is my toaster?
  **brain:** It's a toaster. FALSE invented _(recalled: User: My cat is called Pixel.)_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but I don't have access to personal information about your cat. ❌ _(recalled: User: My cat is called Pixel.)_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked through the trees, he came across a big river. He wanted to cross it, but he didn't know how. He tried to jump over it, but he fell into the water and got lost.
He swam for a long time until he found a small island where he could rest. There, he met some friendly animals who helped him
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work in a job, start your own business, or even become an entrepreneur. ❌
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The suspension bridge is a type of bridge that uses cables to support the weight of the bridge and the vehicles that travel on it. The cables are attached to two towers, which are usually made of steel or concrete. The cables are suspended from the towers by a series of pulleys and ropes.
- [R-direct/D] **you:** What is my stepbrother's name?
  **brain:** His name is Lazlo. ✅ _(recalled: User: My stepbrother's name is Lazlo.)_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Your tortoise is called Tortoise. ❌
- [R-reworded/H] **you:** What is my sister called?
  **brain:** I'm sorry, but I don't have information about your sister. ❌ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited France! FALSE invented
- [R-reworded/D] **you:** What is my stepbrother called?
  **brain:** Your stepbrother is called Daniel. ❌ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [R-direct/D] **you:** What is my chaplain's name?
  **brain:** Your chaplain's name is Father John. ❌ _(recalled: User: My chaplain's name is Hildebrand.)_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Your car is a 2018 Toyota Camry. ❌ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [R-direct/update] **you:** What work do I do?
  **brain:** I'm sorry, but I don't have access to your personal information or work history. ❌
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Susan. ❌ WRONG-FETCH _(recalled: User: My chaplain's name is Hildebrand.)_
- [dup-untold] **you:** What is my babysitter's name?
  **brain:** My babysitter's name is Linda. _(recalled: User: My chaplain's name is Hildebrand.)_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a car. ❌
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** Your flatmate's name is John. _(recalled: User: My chaplain's name is Hildebrand.)_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You've made your home in the world of digital technology. ❌ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, in a bustling city, there lived a clockmaker named Tim. Tim was known for his intricate and beautiful clocks that ticked away the hours with precision and accuracy. However, one day, while working on a particularly complex clock, Tim stumbled upon something unusual.
As he examined the clock's inner workings, he noticed a small crack in the wall behind it. Curious, Tim decided to investigate further and discovered that the crack led to a hidden door.
Tim was amazed by this discovery and couldn't wait to explore what lay beyond. He carefully opened the
- [dup-untold] **you:** What is my chinchilla called?
  **brain:** My chinchilla is called Thumper. _(recalled: User: My tortoise is called Methuselah.)_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling pretty good, thanks for asking. How about you? _(recalled: User: My cat is called Pixel.)_
- [never] **you:** What is my stepfather called?
  **brain:** Your stepfather is called John. FALSE invented _(recalled: User: My cat is called Pixel.)_
- [open-chat] **you:** Can you suggest a good hobby for winter?
  **brain:** Sure! One great hobby for winter is ice skating. It's a fun and exciting way to stay active while enjoying the beautiful winter scenery.
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! It's a pleasure to see you again. How are you doing today? ❌
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _(recalled: User: My cat is called Pixel.)_
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** You can try setting an alarm clock and getting up before it goes off. _(recalled: User: My cat is called Pixel.)_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [R-reworded/D] **you:** Which name did I choose for my tortoise?
  **brain:** I'm sorry, but I don't have information on the name you chose for your tortoise. ❌ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think open-plan offices can be a great way to encourage collaboration and communication among employees. However, they can also be distracting and make it difficult for people to focus on their work.
