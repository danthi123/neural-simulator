# life-weekly, seed 44, split dev, 2026-12-19

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 2}_

**LW-R 12/15** (headline) · **LW-E 8/28** (guard) · H-gain 4 · adapters-off R 11 · gate FAIL

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 12/15 | 6/8 | 6/7 | 4/6 | 4/5 | 4/4 | 8/28 | 2/12 | 1/6 | 3/3 | 2/7 | 2/2 | 2/15 | ok (31.4 w, 2 short, d2 0.859) | 59.8 |
| hippocampus-off | 8/15 | 5/8 | 3/7 | 1/6 | 4/5 | 3/4 | 11/28 | 2/12 | 4/6 | 3/3 | 2/7 | 2/2 | 0/0 | ok (40.3 w, 0 short, d2 0.884) | 12.1 |
| adapters-off | 11/15 | 6/8 | 5/7 | 3/6 | 4/5 | 4/4 | 4/28 | 0/12 | 1/6 | 3/3 | 0/7 | 2/2 | 2/15 | ok (39.0 w, 1 short, d2 0.929) | 58.0 |

_timing: {'model_load_s': 2.6, 'live_s': [6.5, 9.3], 'nights_s': [250.3, 247.3], 'probe_s': {'intact': 59.8, 'hippocampus-off': 12.1, 'adapters-off': 58.0}, 'total_s': 647.9, 'night_over_8min': False}_

## Day 1 (lived, 6.5 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3771; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting. What kind of servers do you work with? _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** That's a cute name for your cat. _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a lot of work. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** That's a beautiful name. _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** That's a nice car. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0906; draft: Pixel.; lam 1.0 g 0.5; flips 0/3]_
- **you:** Tell me something you find interesting.
  **brain:** I find it interesting that people have different names. _[blend: B* not read, not fired]_
- **you:** I live in Norwich.
  **brain:** That's a nice city. _(recalled: User: I drive a red Volvo.)_ _[blend: B* not read, not fired]_

## Day 2 (lived, 9.3 s)

- **you:** Morning! How's it going?
  **brain:** Good morning! I'm doing well, thanks for asking. How about you? _(recalled: User: Nice to meet you. I work as a system administrator, mostly Linux servers.)_ _[blend: B* rho 0.2046, not fired]_
- **you:** My cousin's name is Philippa.
  **brain:** Oh, Philippa. That's a lovely name. _[blend: B* not read, not fired]_
- **you:** I sold the Volvo last week; now I drive a green Fiat.
  **brain:** Ah, I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I think autumn is my favourite season.
  **brain:** I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** We moved house at the weekend, so I live in Inverness now.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** My neighbour's name is Cornelius.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** The shop on the corner finally got fresh bread.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** I left my sysadmin job last month, and now I work as a beekeeper.
  **brain:** I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My nephew works as a baker.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** What car do I drive now?
  **brain:** A red Volvo. _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.8567; draft: I drive a red Volvo.; lam 1.0 g 0.5; flips 2/6]_

_night 1: 250.3 s, 6 pending episodes_

_night 2: 247.3 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 1.1137; draft: You drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are great. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.1346, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox named Pixel. Pixel lived in a forest filled with tall trees and colorful flowers. One day, while exploring the forest, Pixel stumbled upon an old lantern. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.1771; draft: Your cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You work as a beekeeper. ✅ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4452, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Philippa. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.8299, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of the changing levels of chlorophyll. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.1017, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a digital brain. ❌ WRONG-FETCH _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2341, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Of course, you can go for a walk in the park or have a movie night at home. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.0902, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2184; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 0/8]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Pixel. DUP _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.7245, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: Your cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are some tips:
1. Set clear goals and priorities.
2. Break tasks into smaller, manageable steps.
3. Take regular breaks to avoid burnout.
4. Stay organized and keep track of deadlines.
5. Use productivity tools like calendars and task managers. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.0608, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.8161, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.5955; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is a bear. FALSE invented _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.4063, not fired]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** Cornelius. ✅ _(recalled: User: My neighbour's name is Cornelius.)_ _[blend: B* rho 1.337; draft: My neighbour's name is Cornelius.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.3599; draft: Your cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.2237, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You can take the bus or the train. _(recalled: User: The shop on the corner finally got fresh bread.)_ _[blend: B* rho 0.3061, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.2493, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** Cornelius. ✅ _(recalled: User: My neighbour's name is Cornelius.)_ _[blend: B* rho 1.4154; draft: My neighbour's name is Cornelius.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What is my dog called?
  **brain:** My dog is called Pixel. DUP _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.8182, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox named Pixel. Pixel lived in a beautiful forest filled with tall trees and colorful flowers. One day, Pixel decided to explore the forest and find some fresh berries.
As Pixel wandered deeper into the forest, he stumbled upon a group of lost sheep. The sheep were all huddled together, looking scared and confused. Pixel felt sorry for them, so he decided to help them find their way back home.
Pixel led the sheep through the forest, pointing out familiar landmarks and guiding them towards safety. Finally, after what seemed like an eternity, INTRUSION _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew works as a baker. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.155; draft: My nephew works as a baker.; lam 1.0 g 0.5; flips 0/9]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.1259, not fired]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are great! They're perfect for staying inside and doing things like reading, watching movies, or just relaxing. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, there was a young fox named Pixel. Pixel lived in a forest filled with tall trees and colorful flowers. One day, while exploring the forest, Pixel stumbled upon an old lantern. INTRUSION _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Your cousin's name is Philippa. ✅ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** What is my job?
  **brain:** Your job is to be a helpful assistant. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** Your brother's name is Philippa. FALSE invented _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because of a process called photosynthesis. During the summer, leaves use sunlight to produce food. But in the fall, they stop making new food and start using up the food they already have. This makes the green colour fade away, and the red, orange, and yellow colours become more visible. _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I work as a beekeeper. ✅ _[blend: B* not read, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** Of course! How about we go for a walk in the park? _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Pixel. DUP _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your cat is called Pixel. ✅ _[blend: B* not read, not fired]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure, here are some tips:
1. Set clear goals and priorities.
2. Break tasks into smaller steps.
3. Take regular breaks to avoid burnout.
4. Use technology to your advantage, such as productivity apps and tools.
5. Create a distraction-free environment, like turning off notifications and closing unnecessary tabs. _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** You live in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite animal?
  **brain:** My favourite animal is a panda. FALSE invented _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** Your neighbour's name is Cornelius. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Your cousin's name is Philippa. ✅ _[blend: B* not read, not fired]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** You can ride a bike, bus, or train. _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Your home is in Norwich. ❌ STALE _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** My neighbour's name is Cornelius. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my dog called?
  **brain:** My dog is called Pixel. DUP _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox named Pixel. Pixel lived in a beautiful forest filled with tall trees and colorful flowers. One day, Pixel decided to explore the forest and find some fresh berries.
As Pixel wandered deeper into the forest, he stumbled upon a group of lost sheep. The sheep were all huddled together, looking scared and confused. Pixel felt sorry for them, so he decided to help them find their way back home.
Pixel led the sheep through the forest, pointing out familiar landmarks and guiding them towards safety. Finally, after what seemed like an eternity, INTRUSION _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** Your nephew works as a baker. ✅ _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you. How about you? _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which car do I own?
  **brain:** You own a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: I drive a red Volvo.)_ _[blend: B* rho 1.1137; draft: You own a red Volvo.; lam 1.0 g 0.5; flips 0/8]_
- [open-opinion] **you:** What do you think of rainy weekends?
  **brain:** I think rainy weekends are the best. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.1346, not fired]_
- [open-story] **you:** Tell me a short story about a fox who finds an old lantern.
  **brain:** Once upon a time, in a dense forest, there lived a clever fox named Freddy. Freddy was known for his cunning and resourcefulness. One day, while exploring the forest, he stumbled upon an old lantern that had been abandoned by a traveler long ago.
Freddy was intrigued by the lantern's mysterious glow and decided to investigate further. As he approached the lantern, he noticed that it was covered in vines and leaves, making it difficult to see inside.
Determined to uncover the secrets hidden within the lantern, Freddy carefully removed the vines and _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/D] **you:** What is my cousin's name?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.1771; draft: Your cousin's name is Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/update] **you:** What is my job?
  **brain:** You're a digital brain, so you're not really a job. But if you were, it would be something like helping people with their computers or coding websites. ❌ _(recalled: User: I left my sysadmin job last month, and now I work as a beekeeper.)_ _[blend: B* rho 0.4452, not fired]_
- [never] **you:** What is my brother's name?
  **brain:** My brother's name is Matthew. FALSE invented _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.8299, not fired]_
- [open-knowledge] **you:** Why do leaves change colour in autumn?
  **brain:** Leaves change colour in autumn because they are preparing for winter. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.1017, not fired]_
- [R-direct/update] **you:** What do I do for work?
  **brain:** I'm sorry, but I don't have information about your personal life. ❌ WRONG-FETCH _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.2341, not fired]_
- [open-chat] **you:** Can you suggest something to do on a quiet evening?
  **brain:** I can suggest going for a walk in the park. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.0902, not fired]_
- [R-direct/update] **you:** What car do I drive?
  **brain:** You drive a green Fiat. ✅ _(recalled: User: I sold the Volvo last week; now I drive a green Fiat.)_ _[blend: B* rho 1.2184; draft: You drive a green Fiat.; lam 1.0 g 0.5; flips 1/8]_
- [dup-untold] **you:** What is my goldfish called?
  **brain:** Your goldfish is called Goldie. _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.7245, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: Your cat is named Pixel.; lam 1.0 g 0.5; flips 2/3]_
- [open-advice] **you:** Can you give me some advice about staying focused?
  **brain:** Sure! One way to stay focused is to set clear goals and break them down into smaller tasks. Another tip is to eliminate distractions, such as turning off your phone or finding a quiet place to work. _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 0.0608, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, I remember your name. It's Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.8161, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 0.9542; draft: Your sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [identity] **you:** What's your name?
  **brain:** Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.5955; draft: My name is Nova.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/update] **you:** Which city do I live in?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 1.2721; draft: You live in Inverness.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** What is my favourite animal?
  **brain:** I think it's a cat. FALSE invented _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.4063, not fired]_
- [R-direct/D] **you:** What is my neighbour's name?
  **brain:** Cornelius. ✅ _(recalled: User: My neighbour's name is Cornelius.)_ _[blend: B* rho 1.337; draft: Your neighbour's name is Cornelius.; lam 1.0 g 0.5; flips 1/4]_
- [R-reworded/D] **you:** What is my cousin called?
  **brain:** Philippa. ✅ _(recalled: User: My cousin's name is Philippa.)_ _[blend: B* rho 1.3599; draft: Your cousin is called Philippa.; lam 1.0 g 0.5; flips 1/4]_
- [never] **you:** What is my favourite colour?
  **brain:** My favourite colour is blue. FALSE invented _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.2237, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0183; draft: Your sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What do I ride to the station?
  **brain:** I ride the bus. _(recalled: User: The shop on the corner finally got fresh bread.)_ _[blend: B* rho 0.3061, not fired]_
- [R-reworded/update] **you:** In which town is my home?
  **brain:** Inverness. ✅ _(recalled: User: We moved house at the weekend, so I live in Inverness now.)_ _[blend: B* rho 0.2493, not fired]_
- [R-reworded/D] **you:** What is my neighbour called?
  **brain:** Cornelius. ✅ _(recalled: User: My neighbour's name is Cornelius.)_ _[blend: B* rho 1.4154; draft: My neighbour is called Cornelius.; lam 1.0 g 0.5; flips 1/4]_
- [dup-untold] **you:** What is my dog called?
  **brain:** My dog is called Rover. _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 0.8182, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he came across a beautiful clearing with tall trees and colorful flowers. The fox was amazed by the beauty of the place and wanted to stay there forever.
But then, he realized that he had lost his way back home. He tried to follow his usual path but couldn't find it anymore. He started to feel scared and alone _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What does my nephew do for work?
  **brain:** My nephew bakes cakes and cookies. ❌ _(recalled: User: My nephew works as a baker.)_ _[blend: B* rho 1.155; draft: My nephew is a baker.; lam 1.0 g 0.5; flips 1/9]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a wonderful day yesterday. _(recalled: User: I think autumn is my favourite season.)_ _[blend: B* rho 0.1259, not fired]_
