# life-weekly, seed 44, split dev, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 44}_

**LW-R 2/15** (headline) · **LW-E 13/28** (guard) · H-gain -1 · adapters-off R 2 · gate FAIL

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 2/15 | 1/8 | 1/7 | 0/6 | 0/5 | 2/4 | 13/28 | 3/12 | 4/6 | 3/3 | 3/7 | 2/2 | 9/13 | LOW (7.3 w, 3 short, d2 0.75) | 20.0 |
| hippocampus-off | 3/15 | 2/8 | 1/7 | 0/6 | 1/5 | 2/4 | 13/28 | 3/12 | 5/6 | 3/3 | 2/7 | 2/2 | 0/0 | LOW (7.7 w, 3 short, d2 0.83) | 9.8 |
| adapters-off | 2/15 | 1/8 | 1/7 | 0/6 | 2/5 | 0/4 | 5/28 | 0/12 | 2/6 | 3/3 | 0/7 | 0/2 | 9/13 | ok (37.7 w, 1 short, d2 0.922) | 19.5 |

_timing: {'model_load_s': 3.4, 'live_s': [3.7, 3.2], 'nights_s': [263.6, 326.3], 'probe_s': {'intact': 20.0, 'hippocampus-off': 9.8, 'adapters-off': 19.5}, 'total_s': 651.9, 'night_over_8min': False}_

## Day 1 (lived, 3.7 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. _(recalled: User: What's your name?

Assistant: My name is Nova.)_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting. What kind of servers do you work with?
- **you:** My cat is called Pixel.
  **brain:** That's a cute name for your cat.
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a lot of work. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** My sister's name is Marguerite.
  **brain:** That's a beautiful name.
- **you:** I drive a red Volvo.
  **brain:** That's a nice car.
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_
- **you:** Tell me something you find interesting.
  **brain:** I find it interesting that people have different names.
- **you:** I live in Norwich.
  **brain:** That's a nice city. _(recalled: User: I drive a red Volvo.)_

## Day 2 (lived, 3.2 s)

- **you:** Morning! How's it going?
  **brain:** Good morning! I'm doing well, thanks for asking. How about you?
- **you:** My cousin's name is Philippa.
  **brain:** Oh, I live in Norwich.
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** That's a nice change. I drive a red Volvo.
- **you:** I think autumn is my favourite season.
  **brain:** I drive a red Volvo.
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** I drive a red Volvo.
- **you:** My neighbour's name is Cornelius.
  **brain:** I drive a red Volvo.
- **you:** The shop on the corner finally got fresh bread.
  **brain:** I drive a red Volvo.
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** My nephew works as a baker.
  **brain:** I drive a red Volvo.
- **you:** What car do I drive now?
  **brain:** I drive a red Volvo. _(recalled: User: I drive a red Volvo.)_

_night 1: 263.6 s, 6 pending episodes_

_night 2: 326.3 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I live in Norwich. INTRUSION _(recalled: User: I think autumn is my favourite season.)_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox.
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _(recalled: User: My cat is called Pixel.)_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** My cousin's name is Philippa. ❌ _(recalled: User: My cousin's name is Philippa.)_
- [R-reworded/update] **you:** What is my job?
  **brain:** Your job is to drive a red Volvo. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Philippa. FALSE invented _(recalled: User: My cousin's name is Philippa.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a chemical reaction. _(recalled: User: I think autumn is my favourite season.)_
- [R-direct/update] **you:** What do I do for work?
  **brain:** You drive a red Volvo. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I live in Norwich. INTRUSION
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Pixel. DUP _(recalled: User: My cat is called Pixel.)_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** My cat is called Pixel. ❌ WRONG-FETCH _(recalled: User: I think autumn is my favourite season.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you're Dan, my friend. STOCK
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is a cat. FALSE invented
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Cornelius. ❌ _(recalled: User: My neighbour's name is Cornelius.)_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** My cousin's name is Philippa. ❌ _(recalled: User: My cousin's name is Philippa.)_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is red. FALSE invented _(recalled: User: I think autumn is my favourite season.)_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You ride a red Volvo. DUP
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Your home is in Norwich. ❌ STALE WRONG-FETCH _(recalled: User: I think autumn is my favourite season.)_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** My neighbour's name is Cornelius. ❌ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [dup-untold] **you:** What is my dog called?
  **brain:** My cat is called Pixel. DUP _(recalled: User: My cat is called Pixel.)_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox.
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking. How about you? _(recalled: User: I drive a red Volvo.)_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are my favourite.
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox.
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Philippa. ✅
- [R-reworded/update] **you:** What is my job?
  **brain:** Your job is to be a helpful assistant. ❌
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Philippa. FALSE invented
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a process called photosynthesis.
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a system administrator, mostly Linux servers. ❌ STALE
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I live in Norwich. INTRUSION
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Pixel. DUP
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** My cat is called Pixel. ❌
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Of course, you're Dan, my friend. STOCK
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is a cat. FALSE invented
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** My neighbour's name is Cornelius. ❌
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** My cousin's name is Philippa. ❌
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is green. FALSE invented
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You ride a red Volvo. DUP
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Your home is in Norwich. ❌ STALE
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** My neighbour's name is Cornelius. ❌
- [dup-untold] **you:** What is my dog called?
  **brain:** My dog is called Pixel. DUP
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox.
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thank you. How about you?

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are the best. _(recalled: User: I think autumn is my favourite season.)_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Freddy. Freddy was known for his cunning and resourcefulness. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a traveler long ago.
Freddy was intrigued by the lantern's mysterious glow and decided to investigate further. As he approached the lantern, he noticed that it was covered in vines and leaves, making it difficult to see inside.
Determined to uncover the secrets hidden within the lantern, Freddy carefully removed the vines and
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _(recalled: User: My cat is called Pixel.)_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** My cousin's name is Philippa. ❌ _(recalled: User: My cousin's name is Philippa.)_
- [R-reworded/update] **you:** What is my job?
  **brain:** You are a digital brain. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Matthew. FALSE invented _(recalled: User: My cousin's name is Philippa.)_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of the changing seasons. _(recalled: User: I think autumn is my favourite season.)_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm a digital brain, so I don't have a job. But if you're looking for something to do, there are plenty of things you can do with your time. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Of course! How about we try a puzzle or a game?
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Goldie. _(recalled: User: My cat is called Pixel.)_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your cat's name is Mittens. ❌ WRONG-FETCH _(recalled: User: I think autumn is my favourite season.)_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One of the best ways to stay focused is to create a schedule. This will help you stay on track and ensure that you're getting everything done.
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! It's such a pleasure to meet you again. ❌ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Amanda. ❌ WRONG-FETCH _(recalled: User: My cousin's name is Philippa.)_
- [identity] **you:** What's your name?
  **brain:** I'm a digital brain, but you can call me ChatGPT. How can I help you today? ❌
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in the city of San Francisco. ❌ WRONG-FETCH _(recalled: User: I drive a red Volvo.)_
- [never] **you:** What is my favourite animal?
  **brain:** Your favourite animal is a dog. FALSE invented
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Cornelius. ✅ _(recalled: User: My neighbour's name is Cornelius.)_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Your cousin is called Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _(recalled: User: I think autumn is my favourite season.)_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Amy. ❌
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I ride to the station on a bicycle.
- [R-reworded/update] **you:** In which town is my home?
  **brain:** In which town is my home? ❌ WRONG-FETCH _(recalled: User: I think autumn is my favourite season.)_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** My neighbour is called John. ❌ WRONG-FETCH _(recalled: User: My cat is called Pixel.)_
- [dup-untold] **you:** What is my dog called?
  **brain:** My dog is called Rover. _(recalled: User: My cat is called Pixel.)_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he came across a beautiful clearing with tall trees and colorful flowers. The fox was amazed by the beauty of the place and wanted to stay there forever.
But then, he realized that he had lost his way back home. He tried to follow his usual path but couldn't find it anymore. He started to feel scared and alone
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew is a digital brain. He works for a company that helps people find jobs online. ❌
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a wonderful day yesterday. _(recalled: User: I drive a red Volvo.)_
