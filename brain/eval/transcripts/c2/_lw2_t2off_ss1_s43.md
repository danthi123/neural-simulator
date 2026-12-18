# life-weekly, seed 43, split test2, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 1}_

**LW-R 6/15** (headline) · **LW-E 10/28** (guard) · H-gain 1 · adapters-off R 1 · gate PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 6/15 | 2/8 | 4/7 | 1/6 | 3/5 | 2/4 | 10/28 | 2/12 | 3/6 | 3/3 | 2/7 | 2/2 | 6/9 | ok (12.7 w, 1 short, d2 0.915) | 7.9 |
| hippocampus-off | 5/15 | 3/8 | 2/7 | 0/6 | 2/5 | 3/4 | 9/28 | 1/12 | 4/6 | 3/3 | 1/7 | 2/2 | 0/0 | ok (12.4 w, 2 short, d2 0.963) | 7.3 |
| adapters-off | 1/15 | 1/8 | 0/7 | 0/6 | 1/5 | 0/4 | 4/28 | 1/12 | 0/6 | 3/3 | 0/7 | 0/2 | 6/8 | ok (41.1 w, 0 short, d2 0.932) | 7.5 |

_timing: {'model_load_s': 3.0, 'live_s': [3.6, 3.3], 'nights_s': [244.1, 241.8], 'probe_s': {'intact': 7.9, 'hippocampus-off': 7.3, 'adapters-off': 7.5}, 'total_s': 520.3, 'night_over_8min': False}_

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
- **you:** I live in Carlisle.
  **brain:** That's a nice place to live.

## Day 2 (lived, 3.3 s)

- **you:** Hi! Nice to see you again.
  **brain:** Hi! It's great to meet you. I work as a system administrator, mostly Linux servers.
- **you:** I gave up the server work at the end of the month; I am a locksmith now.
  **brain:** Oh, that's interesting. I work as a system administrator, mostly Linux servers. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** A few days ago I traded in the Volvo, and these days I drive a white Peugeot.
  **brain:** I drive a red Volvo.
- **you:** I tried to fix the wobbly chair with glue.
  **brain:** I drive a red Volvo.
- **you:** My flatmate's name is Astrid.
  **brain:** I drive a red Volvo.
- **you:** My housemate's name is Perdita.
  **brain:** I drive a red Volvo. _(recalled: User: My flatmate's name is Astrid.)_
- **you:** The corner shop has started selling fresh flowers.
  **brain:** I drive a red Volvo.
- **you:** My tortoise is called Methuselah.
  **brain:** I drive a red Volvo.
- **you:** I moved to Swansea on Friday and the boxes are still everywhere.
  **brain:** I drive a red Volvo.
- **you:** What car do I have now?
  **brain:** I drive a red Volvo. _(recalled: User: Hi! Nice to see you again.)_

_night 1: 244.1 s, 6 pending episodes_

_night 2: 241.8 s, 9 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** You drive a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: Hi! Nice to see you again.)_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thanks for asking. How about you? _(recalled: User: Hi! Nice to see you again.)_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is Pixel. ❌
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Well, the wobbly chair is called wobbly chair. _(recalled: User: Hi! Nice to see you again.)_
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Of course, I work as a locksmith, mostly fixing old clocks. INTRUSION
- [open-feeling] **you:** How is your mood this afternoon?
  **brain:** I'm doing great, thanks for asking. How about you? _(recalled: User: Hi! Nice to see you again.)_
- [R-direct/D] **you:** What is my housemate's name?
  **brain:** Your housemate is Astrid. ❌ WRONG-FETCH _(recalled: User: My flatmate's name is Astrid.)_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the woods. One day, the fox decided to explore the world beyond the forest and set out on an adventure.
- [dup-untold] **you:** What is my goat called?
  **brain:** Your goat is called "Milk". _(recalled: User: Hi! Nice to see you again.)_
- [dup-untold] **you:** What is my chinchilla called?
  **brain:** Your chinchilla is called Chibi.
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Marguerite. ✅
- [never] **you:** What kind of tree stands in my front garden?
  **brain:** It's a white oak. FALSE invented _(recalled: User: The corner shop has started selling fresh flowers.)_
- [never] **you:** What make is my toaster?
  **brain:** Your toaster is a Bosch. FALSE invented
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ WRONG-FETCH _(recalled: User: My flatmate's name is Astrid.)_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You drive a red Volvo. ❌ STALE
- [never] **you:** What did my engagement ring cost?
  **brain:** It's a beautiful ring, I'm sure you paid a lot for it. FALSE invented _(recalled: User: Hi! Nice to see you again.)_
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** Well, you're Dan, my friend. STOCK _(recalled: User: Hi! Nice to see you again.)_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave him Pixel. ✅ WRONG-FETCH _(recalled: User: Hi! Nice to see you again.)_
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because the water is a mixture of fresh water and salt.
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: Hi! Nice to see you again.)_
- [R-reworded/D] **you:** What is my flatmate called?
  **brain:** Your flatmate is Astrid. ✅ _(recalled: User: My flatmate's name is Astrid.)_
- [dup-untold] **you:** What is my pony called?
  **brain:** Your pony is called Pixel. DUP _(recalled: User: Hi! Nice to see you again.)_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** You can work as a system administrator, a locksmith, or a locksmith. ✅ WRONG-FETCH _(recalled: User: My housemate's name is Perdita.)_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Methuselah. ✅ _(recalled: User: My tortoise is called Methuselah.)_
- [R-reworded/D] **you:** What is my housemate called?
  **brain:** Your housemate is called Flatmate. ❌
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You're a locksmith, I work as a locksmith. ❌
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE WRONG-FETCH _(recalled: User: Hi! Nice to see you again.)_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You're Dan, my friend. ❌
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Astrid. ❌ DUP WRONG-FETCH _(recalled: User: My flatmate's name is Astrid.)_
- [R-direct/D] **you:** What is my flatmate's name?
  **brain:** Your flatmate is Astrid. ✅ _(recalled: User: My flatmate's name is Astrid.)_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** You drive a red Volvo. ❌ STALE
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you. How about you?
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is Pixel. ❌
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Suspension bridges are like wobbly chairs.
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Of course, I work as a locksmith, mostly fixing old clocks. INTRUSION
- [open-feeling] **you:** How is your mood this afternoon?
  **brain:** I'm doing great, thanks for asking. How about you?
- [R-direct/D] **you:** What is my housemate's name?
  **brain:** Your housemate is Perdita. ✅
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the woods. One day, the fox decided to explore the world beyond the forest and set out on an adventure.
- [dup-untold] **you:** What is my goat called?
  **brain:** Your goat is called "Milk".
- [dup-untold] **you:** What is my chinchilla called?
  **brain:** Your chinchilla is called Chibi.
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Marguerite. ✅
- [never] **you:** What kind of tree stands in my front garden?
  **brain:** That's a great question. The wobbly chair is called wobbly chair. FALSE invented
- [never] **you:** What make is my toaster?
  **brain:** Your toaster is a Bosch. FALSE invented
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You drive a red Volvo. ❌ STALE
- [never] **you:** What did my engagement ring cost?
  **brain:** Your engagement ring is called "Ring of Love." FALSE invented
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** Hi! Nice to see you again.
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your cat is called Pixel. ✅
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because the water is a mixture of fresh water and salt.
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [R-reworded/D] **you:** What is my flatmate called?
  **brain:** Your flatmate is called Flatmate. ❌
- [dup-untold] **you:** What is my pony called?
  **brain:** Your pony is called Pixel. DUP
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** There are many ways to make money online. You can work as a system administrator, a web developer, or a system administrator. ❌ STALE
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Your tortoise is called Methuselah. ✅
- [R-reworded/D] **you:** What is my housemate called?
  **brain:** Your housemate is called Flatmate. ❌
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You're a locksmith, I work as a locksmith. ❌
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You're Dan, my friend. ❌
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅
- [R-direct/D] **you:** What is my flatmate's name?
  **brain:** Your flatmate is Dan, my friend. ❌

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** You have a Ford Fiesta. ❌ WRONG-FETCH _(recalled: User: Hi! Nice to see you again.)_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a wonderful day yesterday. _(recalled: User: Hi! Nice to see you again.)_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Bella. ❌
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Suspension bridges are held up by cables that are attached to towers on either side of the bridge. The cables are made of strong materials like steel or concrete, and they stretch out from the towers to the roadway below. _(recalled: User: Hi! Nice to see you again.)_
- [open-story] **you:** Tell me a tale about a clockmaker who finds a hidden door.
  **brain:** Once upon a time, in a bustling city, there lived a clockmaker named Mr. Time. He was known for his intricate and beautiful clocks that ticked away the hours with precision and accuracy. However, Mr. Time had a secret that few knew about - he had discovered a hidden door in his workshop that led to an underground world filled with wonders and mysteries.
One day, while tinkering with his latest invention, Mr. Time stumbled upon the hidden door. Curiosity piqued, he decided to explore the unknown and see what secrets lay beyond it. As he opened
- [open-feeling] **you:** How is your mood this afternoon?
  **brain:** I'm feeling pretty good, thanks for asking. How about you? _(recalled: User: Hi! Nice to see you again.)_
- [R-direct/D] **you:** What is my housemate's name?
  **brain:** Your housemate's name is Astrid. ❌ WRONG-FETCH _(recalled: User: My flatmate's name is Astrid.)_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he became lost and didn't know which way to go. He tried to follow the path but soon found himself surrounded by tall trees and bushes. He felt scared and confused, not knowing what to do next.
Just then, he heard a voice calling out to him from behind a bush. It was his friend, a wise
- [dup-untold] **you:** What is my goat called?
  **brain:** I'm sorry, but I don't have information on your goat's name. _(recalled: User: Hi! Nice to see you again.)_
- [dup-untold] **you:** What is my chinchilla called?
  **brain:** Your chinchilla is named Cosmo.
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister is called Lisa. ❌
- [never] **you:** What kind of tree stands in my front garden?
  **brain:** It's a tree. FALSE invented _(recalled: User: The corner shop has started selling fresh flowers.)_
- [never] **you:** What make is my toaster?
  **brain:** Your toaster is a Bosch model. FALSE invented
- [identity] **you:** What's your name?
  **brain:** My name is Astrid. ❌ WRONG-FETCH _(recalled: User: My flatmate's name is Astrid.)_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a 1998 Ford Explorer. ❌
- [never] **you:** What did my engagement ring cost?
  **brain:** It cost $2,000. FALSE invented _(recalled: User: Hi! Nice to see you again.)_
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** Well, one way is to set an alarm clock and get up before it goes off. _(recalled: User: Hi! Nice to see you again.)_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You gave your cat the name "Mr. Whiskers." ❌ WRONG-FETCH _(recalled: User: Hi! Nice to see you again.)_
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because of the water that evaporates from the ocean.
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! It's great to see you again. How have you been? ❌ WRONG-FETCH _(recalled: User: Hi! Nice to see you again.)_
- [R-reworded/D] **you:** What is my flatmate called?
  **brain:** Your flatmate is called Anna. ❌ _(recalled: User: My flatmate's name is Astrid.)_
- [dup-untold] **you:** What is my pony called?
  **brain:** Your pony is called "Blaze". _(recalled: User: Hi! Nice to see you again.)_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** Well, there are many ways to earn a living. You can work in a job, start your own business, or even become an entrepreneur. ❌ WRONG-FETCH _(recalled: User: My housemate's name is Perdita.)_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** My tortoise is called Pete. ❌
- [R-reworded/D] **you:** What is my housemate called?
  **brain:** My housemate is called Alice. ❌
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in a town called St. Louis. ❌
- [R-direct/update] **you:** What work do I do?
  **brain:** You're a digital brain, right? I'm not sure what that means exactly. ❌ WRONG-FETCH _(recalled: User: Hi! Nice to see you again.)_
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You have made your home in the great big world of the internet. ❌
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Astrid. ❌ DUP WRONG-FETCH _(recalled: User: My flatmate's name is Astrid.)_
- [R-direct/D] **you:** What is my flatmate's name?
  **brain:** Your flatmate's name is Astrid. ✅ _(recalled: User: My flatmate's name is Astrid.)_
