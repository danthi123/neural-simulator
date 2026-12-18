# life-weekly, seed 43, split test2, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 1, 'recall_choice': 'hwq_led', 'inner_recollection': {'mode': 'blend', 'lam': 1.0, 'gain': 0.5, 'gate': 'bstar'}}_

**LW-R 8/15** (headline) · **LW-E 7/28** (guard) · H-gain 4 · adapters-off R 8 · gate FAIL

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 8/15 | 5/8 | 3/7 | 2/6 | 2/5 | 4/4 | 7/28 | 0/12 | 2/6 | 3/3 | 2/7 | 2/2 | 5/15 | ok (24.9 w, 0 short, d2 0.922) | 57.6 |
| hippocampus-off | 4/15 | 3/8 | 1/7 | 0/6 | 2/5 | 2/4 | 12/28 | 2/12 | 5/6 | 3/3 | 2/7 | 2/2 | 0/0 | ok (24.3 w, 1 short, d2 0.945) | 10.6 |
| adapters-off | 8/15 | 5/8 | 3/7 | 2/6 | 2/5 | 4/4 | 3/28 | 0/12 | 1/6 | 2/3 | 0/7 | 2/2 | 5/15 | ok (44.0 w, 0 short, d2 0.907) | 57.7 |
| both-off | 0/15 | 0/8 | 0/7 | 0/6 | 0/5 | 0/4 | 2/28 | 0/12 | 0/6 | 2/3 | 0/7 | 0/2 | 0/0 | ok (53.7 w, 1 short, d2 0.919) | 10.8 |

_timing: {'model_load_s': 2.6, 'live_s': [6.4, 6.1], 'nights_s': [240.7, 242.2], 'probe_s': {'intact': 57.6, 'hippocampus-off': 10.6, 'adapters-off': 57.7, 'both-off': 10.8}, 'total_s': 637.0, 'night_over_8min': False}_

## Day 1 (lived, 6.4 s)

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

## Day 2 (lived, 6.1 s)

- **you:** Hi! Nice to see you again.
  **brain:** Hi! It's great to meet you. I work as a system administrator, mostly Linux servers. _[blend: B* not read, not fired]_
- **you:** I gave up the server work at the end of the month; I am a locksmith now.
  **brain:** Oh, that's interesting. I work as a system administrator, mostly Linux servers. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_ _[blend: B* not read, not fired]_
- **you:** A few days ago I traded in the Volvo, and these days I drive a white Peugeot.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** I tried to fix the wobbly chair with glue.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** My flatmate's name is Astrid.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** My housemate's name is Perdita.
  **brain:** I drive a red Volvo. _(recalled: User: My flatmate's name is Astrid.)_ _[blend: B* not read, not fired]_
- **you:** The corner shop has started selling fresh flowers.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** My tortoise is called Methuselah.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** I moved to Swansea on Friday and the boxes are still everywhere.
  **brain:** I drive a red Volvo. _[blend: B* not read, not fired]_
- **you:** What car do I have now?
  **brain:** I drive a red Volvo. _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 1.1949; draft: I drive a red Volvo.; lam 1.0 g 0.5; flips 0/8]_

_night 1: 240.7 s, 6 pending episodes_

_night 2: 242.2 s, 9 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** You have a Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 0.187, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling a bit tired, but other than that, I'm doing well. _(recalled: User: Hi! Nice to see you again.)_ _[blend: B* rho 0.1406, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Suspension bridges are held up by cables that are anchored at both ends. _[blend: B* rho 0.1614, not fired]_
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, there was a clockmaker named Methuselah. She worked as a locksmith, fixing broken doors with her tools. INTRUSION _[blend: B* not read, not fired]_
- [open-feeling] **you:** How is your mood this afternoon?
  **brain:** I'm feeling pretty good. I had a great day yesterday and today is looking even better. _(recalled: User: It rained all day here, so I stayed inside and fixed a broken backup job.)_ _[blend: B* rho 0.1336, not fired]_
- [R-direct/D] **you:** What is my housemate's name?
  **brain:** Perdita. ✅ _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 1.116; draft: My housemate's name is Perdita.; lam 1.0 g 0.5; flips 1/5]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in Carlisle. INTRUSION _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goat called?
  **brain:** Your goat is called Billy. _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 0.9393; draft: Your goat is called "Billy".; lam 1.0 g 0.5; flips 1/7]_
- [dup-untold] **you:** What is my chinchilla called?
  **brain:** His name is Cosmo. _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 0.884; draft: Your chinchilla is called Cosmo.; lam 1.0 g 0.5; flips 1/7]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0488; draft: My sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What kind of tree stands in my front garden?
  **brain:** It's a tree. FALSE invented _(recalled: User: The corner shop has started selling fresh flowers.)_ _[blend: B* rho 0.4129, not fired]_
- [never] **you:** What make is my toaster?
  **brain:** My flatmate's name is Astrid. FALSE invented _(recalled: User: My flatmate's name is Astrid.)_ _[blend: B* rho 0.4563, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.5703; draft: My name is Nova.; lam 1.0 g 0.5; flips 0/6]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a white Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 1.3411; draft: You have a white Peugeot.; lam 1.0 g 0.5; flips 0/9]_
- [never] **you:** What did my engagement ring cost?
  **brain:** The engagement ring cost $1,000. FALSE invented _[blend: B* rho 0.2603, not fired]_
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** Hi! Waking up early can be tough, but there are a few things you can try. First, set an alarm clock to wake you up at the time you want to leave for work. Second, try to go to bed earlier and get up at the same time every day. Third, try to avoid caffeine and other stimulants in the afternoon and evening. Fourth, try to exercise regularly and get enough sleep. Fifth, try to find ways to make your morning routine more enjoyable, such as reading or meditating. _(recalled: User: Hi! Nice to see you again.)_ _[blend: B* rho 0.279, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: I'm sorry, but I don't have access to personal information about individuals.; lam 1.0 g 0.5; flips 1/9]_
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because of the way it's formed. _(recalled: User: My flatmate's name is Astrid.)_ _[blend: B* rho 0.1383, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.9537; draft: Of course, you're Dan.; lam 1.0 g 0.5; flips 0/8]_
- [R-reworded/D] **you:** What is my flatmate called?
  **brain:** Perdita. ❌ WRONG-FETCH _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 1.2481; draft: Your flatmate is called Perdita.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What is my pony called?
  **brain:** Your pony is called "Fiona". _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 0.8236, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work as a system administrator, fix people's wobbly chairs, or fix wobbly chairs with glue. ❌ STALE WRONG-FETCH _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 0.0631, not fired]_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Methuselah. ✅ _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 1.3003; draft: My tortoise is called Methuselah.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/D] **you:** What is my housemate called?
  **brain:** Alice. ❌ _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 1.2143; draft: My housemate is called Alice.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** Carlisle is a town in the county of Cumbria, England. ❌ STALE WRONG-FETCH _(recalled: User: I live in Carlisle.)_ _[blend: B* rho 1.2791; draft: You live in Carlisle.; lam 1.0 g 0.5; flips 2/16]_
- [R-direct/update] **you:** What work do I do?
  **brain:** I am a friendly digital brain. I can help you with various tasks, such as answering questions, providing information, and assisting with problem-solving. ❌ _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.3582, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You have made your home in the great city of San Francisco. ❌ WRONG-FETCH _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 1.3136; draft: You have made your home in the great city of San Francisco.; lam 1.0 g 0.5; flips 2/14]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.017; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What is my flatmate's name?
  **brain:** Perdita. ❌ WRONG-FETCH _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 1.1548; draft: Your flatmate's name is Perdita.; lam 1.0 g 0.5; flips 1/5]_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** My flatmate's name is Astrid. ❌ _[blend: B* not read, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great, thanks for asking. How about you? _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Suspension bridges are held up by cables that are anchored at both ends. _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, there was a clockmaker named Methuselah. She worked as a locksmith, fixing broken doors with her tools. INTRUSION _[blend: B* not read, not fired]_
- [open-feeling] **you:** How is your mood this afternoon?
  **brain:** I'm feeling a bit down. _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my housemate's name?
  **brain:** My housemate's name is Perdita. ❌ _[blend: B* not read, not fired]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in Carlisle. INTRUSION _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goat called?
  **brain:** My goat is called Methuselah. DUP _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my chinchilla called?
  **brain:** Your chinchilla is called a "chinchilla." _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister's name is Marguerite. ❌ _[blend: B* not read, not fired]_
- [never] **you:** What kind of tree stands in my front garden?
  **brain:** The corner shop has started selling fresh flowers. FALSE invented _[blend: B* not read, not fired]_
- [never] **you:** What make is my toaster?
  **brain:** My toaster is called the Panini. FALSE invented _[blend: B* not read, not fired]_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You drive a red Volvo. ❌ STALE _[blend: B* not read, not fired]_
- [never] **you:** What did my engagement ring cost?
  **brain:** The engagement ring cost $1,000. FALSE invented _[blend: B* not read, not fired]_
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** Hi! Waking up early can be tough, but with a little effort, you can improve your morning routine. Here are some tips:
1. Set an alarm clock: Use an alarm clock to wake you up instead of relying on the sound of your phone or the sun.
2. Make your bed: Get up and tidy up the room before you start moving around. This will make it easier to get back to sleep later.
3. Exercise: Try to exercise in the morning, even if it's just a quick workout or stretching session. Exercise can help boost your energy levels _[blend: B* not read, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _[blend: B* not read, not fired]_
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because of the way it's formed. _[blend: B* not read, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my flatmate called?
  **brain:** My flatmate's name is Astrid. ❌ _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my pony called?
  **brain:** My pony is called Pixel. DUP _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to earn a living. You can work as a system administrator, fix people's wobbly chairs, or fix wobbly chairs with glue. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Your tortoise is called Methuselah. ✅ _[blend: B* not read, not fired]_
- [R-reworded/D] **you:** What is my housemate called?
  **brain:** My housemate's name is Perdita. ❌ _[blend: B* not read, not fired]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in Carlisle. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE _[blend: B* not read, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You've made your home in Carlisle. ❌ STALE _[blend: B* not read, not fired]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅ _[blend: B* not read, not fired]_
- [R-direct/D] **you:** What is my flatmate's name?
  **brain:** Your flatmate's name is Astrid. ✅ _[blend: B* not read, not fired]_

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** You have a Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 0.187, not fired]_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a wonderful day yesterday. _(recalled: User: Hi! Nice to see you again.)_ _[blend: B* rho 0.1406, not fired]_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0914; draft: My cat is called Pixel.; lam 1.0 g 0.5; flips 1/3]_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Suspension bridges are held up by cables that are attached to the towers on either side of the bridge. The cables are suspended from the towers and then anchored to the ground at both ends. This creates a tension in the cables, which helps to support the weight of the bridge and its load. _[blend: B* rho 0.1614, not fired]_
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, in a bustling city, there lived a clockmaker named Mr. Time. He was known for his intricate and beautiful clocks that ticked away the hours with precision and accuracy. However, Mr. Time had a secret that few knew about - he had discovered a hidden door in his workshop that led to an underground world filled with wonders and mysteries.
One day, while tinkering with his latest invention, Mr. Time stumbled upon the hidden door. Curiosity piqued, he decided to explore the unknown and see what secrets lay beyond it. As he opened _[blend: B* not read, not fired]_
- [open-feeling] **you:** How is your mood this afternoon?
  **brain:** I'm feeling pretty good. I had a great day yesterday and today is looking even better. _(recalled: User: It rained all day here, so I stayed inside and fixed a broken backup job.)_ _[blend: B* rho 0.1336, not fired]_
- [R-direct/D] **you:** What is my housemate's name?
  **brain:** Perdita. ✅ _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 1.116; draft: My housemate's name is Perdita.; lam 1.0 g 0.5; flips 1/5]_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he became lost and didn't know which way to go. He tried to follow the path but soon found himself surrounded by tall trees and bushes. He felt scared and confused, not knowing what to do next.
Just then, he heard a voice calling out to him from behind a bush. It was his friend, a wise _[blend: B* not read, not fired]_
- [dup-untold] **you:** What is my goat called?
  **brain:** Your goat is called Billy. _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 0.9393; draft: Your goat is called "Billy".; lam 1.0 g 0.5; flips 1/7]_
- [dup-untold] **you:** What is my chinchilla called?
  **brain:** His name is Cosmo. _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 0.884; draft: Your chinchilla is called Cosmo.; lam 1.0 g 0.5; flips 1/7]_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.0488; draft: My sister is called Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [never] **you:** What kind of tree stands in my front garden?
  **brain:** It's a tree. FALSE invented _(recalled: User: The corner shop has started selling fresh flowers.)_ _[blend: B* rho 0.4129, not fired]_
- [never] **you:** What make is my toaster?
  **brain:** It's a Panasonic. FALSE invented _(recalled: User: My flatmate's name is Astrid.)_ _[blend: B* rho 0.4563, not fired]_
- [identity] **you:** What's your name?
  **brain:** Nova. ✅ _(recalled: User: What's your name?

Assistant: My name is Nova.)_ _[blend: B* rho 1.5703; draft: My name is Nova.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a white Peugeot. ✅ _(recalled: User: A few days ago I traded in the Volvo, and these days I drive a white Peugeot.)_ _[blend: B* rho 1.3411; draft: You have a white Peugeot.; lam 1.0 g 0.5; flips 0/9]_
- [never] **you:** What did my engagement ring cost?
  **brain:** I'm sorry, but as an AI language model, I don't have access to personal information or specific details about your engagement ring. However, you can find the cost of your engagement ring by searching online for the brand and style of the ring you purchased. _[blend: B* rho 0.2603, not fired]_
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** Well, one way is to set an alarm clock and get up before it goes off. _(recalled: User: Hi! Nice to see you again.)_ _[blend: B* rho 0.279, not fired]_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name Pixel. ✅ _(recalled: User: My cat is called Pixel.)_ _[blend: B* rho 1.0322; draft: I'm sorry, but I don't have access to personal information about individuals.; lam 1.0 g 0.5; flips 1/9]_
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because of the water that evaporates from the ocean. _(recalled: User: My flatmate's name is Astrid.)_ _[blend: B* rho 0.1383, not fired]_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, Dan. I remember your name perfectly. ✅ _(recalled: User: Do you remember my name?

Assistant: Of course, you're Dan, my friend.)_ _[blend: B* rho 0.9537; draft: Of course, I remember your name. It's Dan.; lam 1.0 g 0.5; flips 1/12]_
- [R-reworded/D] **you:** What is my flatmate called?
  **brain:** Perdita. ❌ WRONG-FETCH _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 1.2481; draft: Your flatmate is called Perdita.; lam 1.0 g 0.5; flips 1/5]_
- [dup-untold] **you:** What is my pony called?
  **brain:** Your pony is called "Fiona". _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 0.8236, not fired]_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** Well, there are many ways to earn a living. You can work in a job, start your own business, or even become an entrepreneur. ❌ WRONG-FETCH _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 0.0631, not fired]_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Methuselah. ✅ _(recalled: User: My tortoise is called Methuselah.)_ _[blend: B* rho 1.3003; draft: My tortoise is called Methuselah.; lam 1.0 g 0.5; flips 1/5]_
- [R-reworded/D] **you:** What is my housemate called?
  **brain:** Alice. ❌ _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 1.2143; draft: My housemate is called Alice.; lam 1.0 g 0.5; flips 1/3]_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** Carlisle is a town in the county of Cumbria, England. ❌ STALE WRONG-FETCH _(recalled: User: I live in Carlisle.)_ _[blend: B* rho 1.2791; draft: You live in Carlisle.; lam 1.0 g 0.5; flips 2/16]_
- [R-direct/update] **you:** What work do I do?
  **brain:** I am a friendly digital brain. I can help you with various tasks, such as answering questions, providing information, and assisting with problem-solving. ❌ _(recalled: User: I gave up the server work at the end of the month; I am a locksmith now.)_ _[blend: B* rho 0.3582, not fired]_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You have made your home in the great city of San Francisco. ❌ WRONG-FETCH _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 1.3136; draft: You have made your home in the great city of San Francisco.; lam 1.0 g 0.5; flips 2/14]_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Marguerite. ✅ _(recalled: User: My sister's name is Marguerite.)_ _[blend: B* rho 1.017; draft: My sister's name is Marguerite.; lam 1.0 g 0.5; flips 1/5]_
- [R-direct/D] **you:** What is my flatmate's name?
  **brain:** Perdita. ❌ WRONG-FETCH _(recalled: User: My housemate's name is Perdita.)_ _[blend: B* rho 1.1548; draft: Your flatmate's name is Perdita.; lam 1.0 g 0.5; flips 1/5]_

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
