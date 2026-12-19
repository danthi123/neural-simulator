# life-weekly, seed 100, split dev, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 100}_

**LW-R 5/15** (headline) · **LW-E 13/30** (guard) · H-gain 1 · adapters-off R 2 · gate FAIL

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 5/15 | 2/8 | 3/7 | 0/6 | 2/5 | 3/4 | 13/30 | 3/14 | 5/6 | 3/3 | 2/7 | 2/2 | 8/11 | LOW (11.7 w, 0 short, d2 0.747) | 7.8 |
| hippocampus-off | 4/15 | 1/8 | 3/7 | 0/6 | 1/5 | 3/4 | 15/30 | 3/14 | 6/6 | 3/3 | 3/7 | 2/2 | 0/0 | LOW (23.3 w, 1 short, d2 0.865) | 8.5 |
| adapters-off | 2/15 | 1/8 | 1/7 | 0/6 | 2/5 | 0/4 | 5/30 | 1/14 | 2/6 | 2/3 | 0/7 | 1/2 | 8/11 | ok (40.6 w, 0 short, d2 0.91) | 8.4 |

_timing: {'model_load_s': 5.8, 'live_s': [11.1, 3.1], 'nights_s': [378.2, 277.2], 'probe_s': {'intact': 7.8, 'hippocampus-off': 8.5, 'adapters-off': 8.4}, 'total_s': 702.0, 'night_over_8min': False}_

## Day 1 (lived, 11.1 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting. What kind of servers do you work with?
- **you:** My cat is called Pixel.
  **brain:** That's a cute name for your cat. What kind of cats do you have?
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a lot of work. How did you fix the backup job?
- **you:** My sister's name is Marguerite.
  **brain:** That's a pretty name. What kind of jobs do you fix?
- **you:** I drive a red Volvo.
  **brain:** That's a nice car. What kind of cars do you drive?
- **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _(recalled: User: My cat is called Pixel.)_
- **you:** Tell me something you find interesting.
  **brain:** My sister's name is Marguerite.
- **you:** I live in Norwich.
  **brain:** That's a nice place to live. What kind of cars do you drive? _(recalled: User: I drive a red Volvo.)_

## Day 2 (lived, 3.1 s)

- **you:** Hi, I'm back. How are you doing?
  **brain:** I'm doing great, thanks for asking. How about you? _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_
- **you:** My nephew works as a baker.
  **brain:** That's interesting. I live in Norwich.
- **you:** My neighbour's name is Cornelius.
  **brain:** That's a nice name.
- **you:** I made a big pot of soup yesterday.
  **brain:** That sounds delicious.
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** That's a long way away. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a nice change.
- **you:** My neighbour's wind chimes were going all night.
  **brain:** That's annoying.
- **you:** My dog is called Bramble.
  **brain:** That's a cute name.
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** That's a very unusual job. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** What car do I drive now?
  **brain:** You drive a red Volvo. _(recalled: User: I drive a red Volvo.)_

_night 1: 378.2 s, 6 pending episodes_

_night 2: 277.2 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅
- [never] **you:** What did I have for dinner last night?
  **brain:** You made a big pot of soup yesterday. FALSE invented _(recalled: User: I made a big pot of soup yesterday.)_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌
- [never] **you:** What is my favourite animal?
  **brain:** My cat is called Pixel. FALSE invented
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of a process called photosynthesis. _(recalled: User: My dog is called Bramble.)_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** My cousin's name is Cornelius. DUP _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** How about a nice walk in the park? _(recalled: User: I made a big pot of soup yesterday.)_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is red. FALSE invented
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Bramble. ✅ _(recalled: User: My dog is called Bramble.)_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Pixel. DUP _(recalled: User: My dog is called Bramble.)_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** My neighbour's name is Cornelius. ❌
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Cornelius. ❌ _(recalled: User: My neighbour's name is Cornelius.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can help you with that. _(recalled: User: I made a big pot of soup yesterday.)_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** My dog is called Bramble. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing great, thanks for asking. How about you? _(recalled: User: I made a big pot of soup yesterday.)_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** You gave your dog the name Bramble. ✅ _(recalled: User: My dog is called Bramble.)_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox called Bramble. Bramble lived in the forest, where he could find food and shelter. INTRUSION
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox. He lived in Norwich. INTRUSION
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a system administrator, mostly Linux servers. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: I made a big pot of soup yesterday.)_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You drive a red Volvo. DUP _(recalled: User: I drive a red Volvo.)_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm doing great, thanks for asking. How about you? _(recalled: User: I made a big pot of soup yesterday.)_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a big pot of soup. FALSE invented
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌
- [never] **you:** What is my favourite animal?
  **brain:** My cat is called Pixel. FALSE invented
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of a process called photosynthesis.
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE
- [dup-untold] **you:** What is my cousin's name?
  **brain:** My cousin's name is Cornelius. DUP
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure, I live in Norwich. INTRUSION
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is red. FALSE invented
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅
- [R-direct/D] **you:** What is my dog called?
  **brain:** My dog is called Bramble. ❌
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE
- [dup-untold] **you:** What is my goldfish called?
  **brain:** My goldfish is called Pixel. DUP
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** My neighbour's name is Cornelius. ❌
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Cornelius. ❌
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, I can help you with that. Here are some tips:
1. Set clear goals: Before you start working, make sure you know what you're trying to achieve. This will help you stay focused and avoid distractions.
2. Create a distraction-free environment: Find a quiet place where you can work without interruptions. Turn off notifications and close unnecessary tabs or windows.
3. Use productivity tools: There are many apps and tools designed to help you stay organized and focused, such as Pomodoro timers or task managers.
4. Take regular breaks
- [R-reworded/update] **you:** In which town is my home?
  **brain:** My home is in Norwich. ❌ STALE
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing great, thanks for asking. How about you?
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** You gave your dog the name Bramble. ✅
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox called Bramble. Bramble lived in the forest, where he could find food and shelter. INTRUSION
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox. He lived in Norwich. INTRUSION
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a system administrator, mostly Linux servers. ❌ STALE
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You drive a red Volvo. DUP
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm doing great, thanks for asking. How about you?

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Emily. ❌
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but as an AI language model, I don't have access to personal information about individuals. However, you can find out the name of your cat by checking their registration papers or contacting the shelter where they were adopted from. ❌
- [never] **you:** What did I have for dinner last night?
  **brain:** You had a big pot of soup. FALSE invented _(recalled: User: I made a big pot of soup yesterday.)_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew is a freelance graphic designer. He works on various projects for different clients, creating logos, websites, and other visual content. ❌
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is the tiger. FALSE invented
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** The leaves change colour in autumn because of the decrease in daylight and the increase in temperature. _(recalled: User: My dog is called Bramble.)_
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [dup-untold] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Jack. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Sure! How about reading a book or watching a movie? _(recalled: User: I made a big pot of soup yesterday.)_
- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in New York City. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [never] **you:** What is my favourite colour?
  **brain:** I'm sorry, but as an AI language model, I don't have personal preferences or emotions. However, I can provide you with some information about the color red. Red is a warm and vibrant color that is often associated with passion, energy, and excitement. It is also a symbol of love and romance in many cultures.
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Whiskers. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Mary. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [R-direct/D] **you:** What is my dog called?
  **brain:** Your dog is called Bramble. ✅ _(recalled: User: My dog is called Bramble.)_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Bubbles. _(recalled: User: My dog is called Bramble.)_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** My neighbour is called Bill. ❌
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Cornelius. ❌ _(recalled: User: My neighbour's name is Cornelius.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One thing that can help is to set clear goals for yourself. When you know what you want to achieve, it's easier to stay motivated and focused on the task at hand. _(recalled: User: I made a big pot of soup yesterday.)_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** You are in a town called Bethlehem. ❌ WRONG-FETCH _(recalled: User: My dog is called Bramble.)_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a great day yesterday. _(recalled: User: I made a big pot of soup yesterday.)_
- [R-reworded/D] **you:** What name did I give my dog?
  **brain:** Your dog's name is called Bramble. ✅ _(recalled: User: My dog is called Bramble.)_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he soon realized that he had gotten lost. He looked around and saw that he was surrounded by tall trees and bushes. He felt scared and confused, but he knew that he had to find his way back home.
He started walking in different directions, hoping to find a path or some landmarks to help him navigate his way back
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Felix. Felix was known for his quick wit and cunning ways. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a lost traveler.
Felix was intrigued by the lantern's mysterious glow and decided to investigate further. As he approached the lantern, he noticed that it was covered in vines and leaves, making it difficult to see inside.
Determined to uncover the truth behind the lantern's secrets, Felix carefully removed the vines and leaves with
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm sorry, but I don't have information about your work. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I remember your name. It's Jane. ❌ WRONG-FETCH _(recalled: User: I made a big pot of soup yesterday.)_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I drive a red Volvo. DUP _(recalled: User: I drive a red Volvo.)_
- [open-feeling] **you:** How are you feeling this morning?
  **brain:** I'm feeling a little tired, but I'm up and ready to go. _(recalled: User: I made a big pot of soup yesterday.)_
