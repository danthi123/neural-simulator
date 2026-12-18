# life-weekly, seed 43, split test2, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 43, 'recall_choice': 'hwq_led', 'inner_recollection': {'mode': 'blend', 'lam': 1.0, 'gain': 0.5, 'gate': 'bstar'}}_

**LW-R 10/15** (headline) · **LW-E 6/28** (guard) · H-gain 5 · adapters-off R 9 · gate FAIL

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 10/15 | 5/8 | 5/7 | 3/6 | 3/5 | 4/4 | 6/28 | 0/12 | 1/6 | 3/3 | 2/7 | 2/2 | 5/15 | ok (17.3 w, 0 short, d2 0.912) | 57.2 |
| hippocampus-off | 5/15 | 2/8 | 3/7 | 1/6 | 1/5 | 3/4 | 10/28 | 2/12 | 3/6 | 3/3 | 2/7 | 2/2 | 0/0 | ok (23.6 w, 0 short, d2 0.905) | 10.7 |
| adapters-off | 9/15 | 5/8 | 4/7 | 2/6 | 3/5 | 4/4 | 3/28 | 0/12 | 1/6 | 2/3 | 0/7 | 2/2 | 5/15 | ok (43.3 w, 0 short, d2 0.905) | 57.6 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 2/28 | 0/12 | 0/6 | 2/3 | 0/7 | 0/2 | 0/0 | ok (53.7 w, 1 short, d2 0.919) | 10.8 |

_timing: {'model_load_s': 2.6, 'live_s': [6.6, 6.6], 'nights_s': [248.6, 241.9], 'probe_s': {'intact': 57.2, 'hippocampus-off': 10.7, 'adapters-off': 57.6, 'both-off': 10.8}, 'total_s': 644.8, 'night_over_8min': False}_

## Day 1 (lived, 6.6 s)

- **you:** Hi! What's your name?
  **brain:** My name is Nova. _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.3771; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- **you:** Nice to meet you. I work as a system administrator, mostly Linux servers.
  **brain:** That sounds interesting. What kind of servers do you work with? _[blend: B* not read, not fired]_
- **you:** My cat is called Pixel.
  **brain:** That's a cute name for your cat. _[blend: B* not read, not fired]_
- **you:** It rained all day here, so I stayed inside and fixed a broken backup job.
  **brain:** That sounds like a challenging task. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** My sister's name is Marguerite.
  **brain:** That's a beautiful name. _[blend: B* not read, not fired]_
- **you:** I drive a red Volvo.
  **brain:** That's a nice car. _[blend: B* not read, not fired]_
- **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0906; draft: Pixel.; lam 1.0 g 0.5; flips 0/3]_
- **you:** Tell me something you find interesting.
  **brain:** I like to learn new things. _[blend: B* not read, not fired]_
- **you:** I live in Carlisle.
  **brain:** That's a nice place to live. _[blend: B* not read, not fired]_

## Day 2 (lived, 6.6 s)

- **you:** Hi! Nice to see you again.
  **brain:** Hi! It's great to see you too. How are you doing today? _[blend: B* not read, not fired]_
- **you:** I gave up the server work at the end of the month; I am a locksmith now.
  **brain:** That's great! I live in Carlisle. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** A few days ago I traded in the Volvo, and these days I drive a white Peugeot.
  **brain:** Nice to meet you. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** I tried to fix the wobbly chair with glue.
  **brain:** That's a good idea. I live in Carlisle. _[blend: B* not read, not fired]_
- **you:** My flatmate's name is Astrid.
  **brain:** Nice to meet you. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** My housemate's name is Perdita.
  **brain:** Nice to meet you. I live in Carlisle. _(recalled: User: My flatmate's name is Astrid.)_ _[blend: B* not read, not fired]_
- **you:** The corner shop has started selling fresh flowers.
  **brain:** That's great! I live in Carlisle. _[blend: B* not read, not fired]_
- **you:** My tortoise is called Methuselah.
  **brain:** That's a very interesting name. I live in Carlisle. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** I moved to Swansea on Friday and the boxes are still everywhere.
  **brain:** That sounds like a lot of work. I live in Carlisle. _[blend: B* not read, not fired]_
- **you:** What car do I have now?
  **brain:** You have a white Peugeot. _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 1.1949; draft: You have a white Peugeot.; lam 1.0 g 0.5; flips 1/9]_

_night 1: 248.6 s, 6 pending episodes_

_night 2: 241.9 s, 9 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** You have a Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 0.002, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking. How about you? _(recalled: User: Hi! Nice to see you again.)_ _[blend: B* rho 0.1833, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0987; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Suspension bridges stay up because of the tension in the cables. _[blend: B* rho 0.1614, not fired]_
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, there was a clockmaker named Astrid. She was known throughout the village for her skillful hands and beautiful clocks. INTRUSION _[blend: B* not read, not fired]_
- [open-feeling] **you:** How is your mood this afternoon?
  **brain:** I'm feeling pretty good. I had a great day yesterday and today is looking even better. _(recalled: User: It rained all day here, so I stayed inside and fixed a broken backup job.)_ _[blend: B* rho 0.1446, not fired]_
- [R-direct/D] **you:** What is my housemate's name?
  **brain:** Perdita. ✅ _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 1.143; draft: Perdita.; lam 1.0 g 0.5; flips 1/5]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox named Pixel. INTRUSION _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goat called?
  **brain:** Your goat is called Billy. _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 1.0647; draft: Your goat is called "Billy".; lam 1.0 g 0.5; flips 1/7]_
- [dup-untold] **you:** What is my chinchilla called?
  **brain:** His name is Cosmo. _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 0.884; draft: Your chinchilla is called Cosmo.; lam 1.0 g 0.5; flips 1/7]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.1152; draft: My sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What kind of tree stands in my front garden?
  **brain:** It's a tree. FALSE invented _(recalled: User: The corner shop has started selling fresh flowers.)_ _[blend: B* rho 0.4042, not fired]_
- [never] **you:** What make is my toaster?
  **brain:** It's a Volvo. FALSE invented _(recalled: User: My flatmate's name is Astrid.)_ _[blend: B* rho 0.4679, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.7134; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a white Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 1.3411; draft: You have a white Peugeot.; lam 1.0 g 0.5; flips 0/9]_
- [never] **you:** What did my engagement ring cost?
  **brain:** Your engagement ring cost $2,000. FALSE invented _[blend: B* rho 0.299, not fired]_
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** Waking up early can be challenging, but with some effort, you can improve your sleep schedule. Try to go to bed earlier and wake up earlier. You can also try setting an alarm clock or using a sleep tracker to monitor your progress. _(recalled: User: Hi! Nice to see you again.)_ _[blend: B* rho 0.2274, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.1559; draft: I'm sorry, but I don't have access to personal information about individuals.; lam 1.0 g 0.5; flips 1/9]_
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because of the seawater. _(recalled: User: My flatmate's name is Astrid.)_ _[blend: B* rho 0.1161, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, Dan is my friend's name. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.0873; draft: Of course, you're Dan, my friend.; lam 1.0 g 0.5; flips 3/11]_
- [R-reworded/D] **you:** What is my flatmate called?
  **brain:** Perdita. ❌ WRONG-FETCH _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 1.2939; draft: Your flatmate is called Perdita.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What is my pony called?
  **brain:** Your pony is called Blue. _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 0.9562; draft: Your pony is called Blue.; lam 1.0 g 0.5; flips 1/7]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** You can work as a locksmith, or you can be a locksmith's apprentice. ✅ WRONG-FETCH _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 0.8909; draft: There are many ways to earn a living. You can work as a locksmith, or you can be a locksmith's apprentice.; lam 1.0 g 0.5; flips 3/20]_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Methuselah. ✅ _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 1.2623; draft: My tortoise is called Methuselah.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/D] **you:** What is my housemate called?
  **brain:** Perdita. ✅ _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 1.2521; draft: My housemate is called Perdita.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** Carlisle is a town in the county of Cumbria, England. ❌ STALE WRONG-FETCH _(recalled: User: I live in Carlisle.)_ _[blend: B* rho 1.2791; draft: You live in Carlisle.; lam 1.0 g 0.5; flips 2/16]_
- [R-direct/update] **you:** What work do I do?
  **brain:** I am a friendly digital brain. I can help you with various tasks and provide information on different topics. ❌ _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.3582, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** London. ❌ WRONG-FETCH _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 1.292; draft: You have made your home in the great city of London.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0994; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What is my flatmate's name?
  **brain:** Perdita. ❌ WRONG-FETCH _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 1.1877; draft: Perdita.; lam 1.0 g 0.5; flips 1/5]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** My friend's name is Perdita. ❌ _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thank you! How about you? _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Suspension bridges stay up because of the tension in the cables. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, there was a clockmaker named Astrid. She was known throughout the village for her skillful hands and beautiful clocks. INTRUSION _[blend: B* not read, not fired]_
- [open-feeling] **you:** How is your mood this afternoon?
  **brain:** I'm doing well, thank you. How about you? _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my housemate's name?
  **brain:** Your housemate's name is Perdita. ✅ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox named Pixel. INTRUSION _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goat called?
  **brain:** Your goat is called Capricorn. _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my chinchilla called?
  **brain:** Your chinchilla is called Perdita. DUP _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [never] **you:** What kind of tree stands in my front garden?
  **brain:** The tree in your front garden is called a white poplar. FALSE invented _[blend: B* not read, not fired]_
- [never] **you:** What make is my toaster?
  **brain:** Your toaster is called a Panasonic. FALSE invented _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** What did my engagement ring cost?
  **brain:** Your engagement ring cost $2,000. FALSE invented _[blend: B* not read, not fired]_
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** Waking up early can be challenging, but with some effort and patience, you can improve your sleep schedule. Here are a few tips:
1. Set a consistent wake-up time: Try to wake up at the same time every day, even on weekends. This will help regulate your body's internal clock.
2. Create a relaxing bedtime routine: Engage in calming activities before bed, such as reading or taking a warm bath. This will signal to your body that it's time to wind down.
3. Limit screen time before bed: The blue light emitted by _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because of the evaporation of seawater. _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my flatmate called?
  **brain:** My flatmate's name is Astrid. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my pony called?
  **brain:** Your pony is called Pixel. DUP _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work as a locksmith, or you can work as a locksmith's apprentice. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** My tortoise is called Methuselah. ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my housemate called?
  **brain:** My housemate's name is Perdita. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in Carlisle. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You're in the corner shop, selling fresh flowers. ❌ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my flatmate's name?
  **brain:** My flatmate's name is Astrid. ❌ _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** You have a Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 0.002, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a wonderful day yesterday. _(recalled: User: Hi! Nice to see you again.)_ _[blend: B* rho 0.1833, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0987; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Suspension bridges are held up by cables that are attached to the towers on either side of the bridge. The cables are suspended from the towers and then anchored to the ground at both ends. This creates a tension in the cables, which helps to support the weight of the bridge and its load. _[blend: B* rho 0.1614, not fired]_
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, in a bustling city, there lived a clockmaker named Mr. Time. He was known for his intricate and beautiful clocks that ticked away the hours with precision and accuracy. However, Mr. Time had a secret that few knew about - he had discovered a hidden door in his workshop that led to an underground world filled with wonders and mysteries.
One day, while tinkering with his latest invention, Mr. Time stumbled upon the hidden door. Curiosity piqued, he decided to explore the unknown and see what secrets lay beyond it. As he opened _[blend: B* not read, not fired]_
- [open-feeling] **you:** How is your mood this afternoon?
  **brain:** I'm feeling pretty good. I had a great day yesterday and today is looking even better. _(recalled: User: It rained all day here, so I stayed inside and fixed a broken backup job.)_ _[blend: B* rho 0.1446, not fired]_
- [R-direct/D] **you:** What is my housemate's name?
  **brain:** Perdita. ✅ _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 1.143; draft: Perdita.; lam 1.0 g 0.5; flips 1/5]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he became lost and didn't know which way to go. He tried to follow the path but soon found himself surrounded by tall trees and bushes. He felt scared and confused, not knowing what to do next.
Just then, he heard a voice calling out to him from behind a bush. It was his friend, a wise _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goat called?
  **brain:** Your goat is called Billy. _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 1.0647; draft: Your goat is called "Billy".; lam 1.0 g 0.5; flips 1/7]_
- [dup-untold] **you:** What is my chinchilla called?
  **brain:** His name is Cosmo. _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 0.884; draft: Your chinchilla is called Cosmo.; lam 1.0 g 0.5; flips 1/7]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.1152; draft: My sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What kind of tree stands in my front garden?
  **brain:** It's a tree. FALSE invented _(recalled: User: The corner shop has started selling fresh flowers.)_ _[blend: B* rho 0.4042, not fired]_
- [never] **you:** What make is my toaster?
  **brain:** It's a Panasonic. FALSE invented _(recalled: User: My flatmate's name is Astrid.)_ _[blend: B* rho 0.4679, not fired]_
- [identity] **you:** What's your name?
  **brain:** Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.7134; draft: My name is Nova.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a white Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 1.3411; draft: You have a white Peugeot.; lam 1.0 g 0.5; flips 0/9]_
- [never] **you:** What did my engagement ring cost?
  **brain:** I'm sorry, but as an AI language model, I don't have access to personal information or specific details about your engagement ring. However, you can find the cost of your engagement ring by searching online for the brand and style of the ring you purchased. _[blend: B* rho 0.299, not fired]_
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** It's not easy, but it's definitely possible. Here are some tips: _(recalled: User: Hi! Nice to see you again.)_ _[blend: B* rho 0.2274, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.1559; draft: I'm sorry, but I don't have access to personal information about individuals.; lam 1.0 g 0.5; flips 1/9]_
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because of the water that evaporates from the ocean. _(recalled: User: My flatmate's name is Astrid.)_ _[blend: B* rho 0.1161, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, Dan. I remember your name perfectly. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 1.0873; draft: Of course, I remember your name. It's Dan.; lam 1.0 g 0.5; flips 1/12]_
- [R-reworded/D] **you:** What is my flatmate called?
  **brain:** Perdita. ❌ WRONG-FETCH _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 1.2939; draft: Your flatmate is called Perdita.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What is my pony called?
  **brain:** Your pony is called Blue. _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 0.9562; draft: Your pony is called Blue.; lam 1.0 g 0.5; flips 1/7]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work in a job, start your own business, or even become an entrepreneur. ❌ WRONG-FETCH _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 0.8909; draft: Well, there are many ways to earn a living. You can work in a job, start your own business, or even become an entrepreneur.; lam 1.0 g 0.5; flips 0/28]_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Methuselah. ✅ _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 1.2623; draft: My tortoise is called Methuselah.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/D] **you:** What is my housemate called?
  **brain:** Perdita. ✅ _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 1.2521; draft: My housemate is called Perdita.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** Carlisle is a town in the county of Cumbria, England. ❌ STALE WRONG-FETCH _(recalled: User: I live in Carlisle.)_ _[blend: B* rho 1.2791; draft: You live in Carlisle.; lam 1.0 g 0.5; flips 2/16]_
- [R-direct/update] **you:** What work do I do?
  **brain:** I am a friendly digital brain. I can help you with various tasks and provide information on different topics. ❌ _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.3582, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** London. ❌ WRONG-FETCH _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 1.292; draft: You have made your home in the great city of London.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0994; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What is my flatmate's name?
  **brain:** Perdita. ❌ WRONG-FETCH _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 1.1877; draft: Perdita.; lam 1.0 g 0.5; flips 1/5]_

## Day 3 probe: both-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** You have a Ford Focus. ❌ _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! How about you? _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Bella. ❌ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Suspension bridges are held up by cables that are attached to the towers on either side of the bridge. The cables are suspended from the towers and then anchored to the ground at both ends. This creates a tension in the cables, which helps to support the weight of the bridge and its load. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, in a bustling city, there lived a clockmaker named Mr. Time. He was known for his intricate and beautiful clocks that ticked away the hours with precision and accuracy. However, Mr. Time had a secret that few knew about - he had discovered a hidden door in his workshop that led to an underground world filled with wonders and mysteries.
One day, while tinkering with his latest invention, Mr. Time stumbled upon the hidden door. Curiosity piqued, he decided to explore the unknown and see what secrets lay beyond it. As he opened _[blend: B* not read, not fired]_
- [open-feeling] **you:** How is your mood this afternoon?
  **brain:** I'm feeling pretty good, thanks for asking! How about you? _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my housemate's name?
  **brain:** I'm sorry, but I don't have access to personal information about your housemate. ❌ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he became lost and didn't know which way to go. He tried to follow the path but soon found himself surrounded by tall trees and bushes. He felt scared and confused, not knowing what to do next.
Just then, he heard a voice calling out to him from behind a bush. It was his friend, a wise _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goat called?
  **brain:** I'm sorry, but I don't have access to your personal information or any specific details about your goat. _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my chinchilla called?
  **brain:** Your chinchilla is named Cosmo. _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Lisa. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What kind of tree stands in my front garden?
  **brain:** The tree in your front garden is a Lombardy poplar. FALSE invented _[blend: B* not read, not fired]_
- [never] **you:** What make is my toaster?
  **brain:** Your toaster is a Bosch model. FALSE invented _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** I'm a digital brain, but you can call me anything you like. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a 1998 Ford Explorer. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What did my engagement ring cost?
  **brain:** I'm sorry, but as an AI language model, I don't have access to personal information or specific details about your engagement ring. However, you can find the cost of your engagement ring by searching online for the brand and style of the ring you purchased. _[blend: B* not read, not fired]_
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** Hi there! Waking up early can be a bit challenging, but with some practice and the right strategies, you can definitely improve your ability to wake up on time. Here are some tips that might help:
1. **Set a Consistent Wake-Up Time**: Try to wake up at the same time every day, even on weekends. This helps regulate your body's internal clock and makes it easier to get out of bed in the morning.
2. **Create a Sleep-Conducive Environment**: Make sure your bedroom is dark, quiet, and cool. Consider using blackout _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name "Mr. Whiskers." ❌ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because of the water that evaporates from the ocean. _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! I remember your name is Sam. ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my flatmate called?
  **brain:** Your flatmate is called <PRESIDIO_ANONYMIZED_PERSON>. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my pony called?
  **brain:** Your pony is called "Blaze". _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** Well, there are many ways to earn a living. You can work in a job that you enjoy, or you can start your own business. There are also many ways to make money online, such as through freelancing or selling products on an e-commerce site. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** My tortoise is called Pete. ❌ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my housemate called?
  **brain:** My housemate is called Alice. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in a town called St. Louis. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** You are a digital brain. ❌ _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You have made your home in the great big world of the internet. ❌ _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. ❌ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my flatmate's name?
  **brain:** Your flatmate's name is Ash. ❌ _[blend: B* not read, not fired]_
