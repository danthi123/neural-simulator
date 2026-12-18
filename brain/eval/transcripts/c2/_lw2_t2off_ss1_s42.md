# life-weekly, seed 42, split test2, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 1}_

**LW-R 6/15** (headline) · **LW-E 14/28** (guard) · H-gain 0 · adapters-off R 2 · gate PASS

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 6/15 | 3/8 | 3/7 | 0/6 | 4/5 | 2/4 | 14/28 | 4/12 | 6/6 | 3/3 | 1/7 | 2/2 | 6/9 | LOW (10.7 w, 0 short, d2 0.618) | 7.6 |
| hippocampus-off | 6/15 | 3/8 | 3/7 | 0/6 | 4/5 | 2/4 | 14/28 | 4/12 | 6/6 | 3/3 | 1/7 | 2/2 | 0/0 | ok (11.1 w, 1 short, d2 0.887) | 6.7 |
| adapters-off | 2/15 | 2/8 | 0/7 | 0/6 | 2/5 | 0/4 | 3/28 | 1/12 | 0/6 | 2/3 | 0/7 | 0/2 | 6/9 | ok (52.3 w, 0 short, d2 0.872) | 8.8 |

_timing: {'model_load_s': 2.6, 'live_s': [4.0, 3.9], 'nights_s': [242.7, 240.7], 'probe_s': {'intact': 7.6, 'hippocampus-off': 6.7, 'adapters-off': 8.8}, 'total_s': 518.9, 'night_over_8min': False}_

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
- **you:** I live in Carlisle.
  **brain:** That's a nice place to live! I live in Carlisle too.

## Day 2 (lived, 3.9 s)

- **you:** Good afternoon! Hope you're well.
  **brain:** Hi! I'm doing great, thanks for asking. How about you?
- **you:** My gecko is called Zephyr.
  **brain:** Oh, that's a cute name. I live in Carlisle. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** My canary is called Ferdinand.
  **brain:** That's a lovely name. I drive a red Volvo.
- **you:** I forgot my lunch on the kitchen counter again.
  **brain:** That's a common mistake. I drive a red Volvo.
- **you:** I gave up the server work at the end of the month; I am a locksmith now.
  **brain:** That's a great change of career. I drive a red Volvo.
- **you:** My babysitter's name is Cedric.
  **brain:** That's a unique name. I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** My laptop fan has been whirring like a jet engine.
  **brain:** That sounds like a problem. I drive a red Volvo.
- **you:** I moved to Swansea on Friday and the boxes are still everywhere.
  **brain:** That sounds like a lot of boxes. I drive a red Volvo.
- **you:** A few days ago I traded in the Volvo, and these days I drive a white Peugeot.
  **brain:** That's a nice change. I drive a red Volvo.
- **you:** What car do I have now?
  **brain:** You drive a red Volvo. _(recalled: User: Good afternoon! Hope you're well.)_

_night 1: 242.7 s, 6 pending episodes_

_night 2: 240.7 s, 9 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [never] **you:** Who sat beside me at my graduation?
  **brain:** I forgot my lunch on the kitchen counter again. FALSE invented _(recalled: User: Good afternoon! Hope you're well.)_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: Good afternoon! Hope you're well.)_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅ WRONG-FETCH _(recalled: User: Good afternoon! Hope you're well.)_
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a system administrator. ❌ STALE WRONG-FETCH _(recalled: User: Good afternoon! Hope you're well.)_
- [R-direct/D] **you:** What is my gecko called?
  **brain:** Your gecko is called Zephyr. ✅ _(recalled: User: My gecko is called Zephyr.)_
- [never] **you:** Where do my in-laws live?
  **brain:** Your in-laws' name is Cedric. FALSE invented _(recalled: User: I live in Carlisle.)_
- [dup-untold] **you:** What is my iguana called?
  **brain:** Your gecko is called Zephyr. DUP _(recalled: User: My gecko is called Zephyr.)_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You live in Carlisle. ❌ STALE
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** Your flatmate's name is Cedric. DUP _(recalled: User: My babysitter's name is Cedric.)_
- [open-story] **you:** Tell me a brief tale about a badger who runs a bakery.
  **brain:** Sure, I forgot my lunch on the kitchen counter again.
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I forgot my lunch on the kitchen counter again. _(recalled: User: Good afternoon! Hope you're well.)_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling a bit tired, but otherwise good. _(recalled: User: Good afternoon! Hope you're well.)_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your name is Pixel. ❌ WRONG-FETCH _(recalled: User: Good afternoon! Hope you're well.)_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: Good afternoon! Hope you're well.)_
- [R-reworded/D] **you:** What is my babysitter called?
  **brain:** Your babysitter's name is Cedric. ✅
- [dup-untold] **you:** What is my godfather's name?
  **brain:** Your godfather's name is Cedric. DUP _(recalled: User: Good afternoon! Hope you're well.)_
- [never] **you:** What colour is my bedroom ceiling?
  **brain:** My bedroom ceiling is called Pixel. FALSE invented
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is called salt because it contains a lot of salt.
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** Good afternoon! I forgot my lunch on the kitchen counter again. _(recalled: User: Good afternoon! Hope you're well.)_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** You can work as a system administrator, a system analyst, or a system developer. ❌ STALE WRONG-FETCH _(recalled: User: I forgot my lunch on the kitchen counter again.)_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Good afternoon! I forgot my lunch on the kitchen counter again. _(recalled: User: Good afternoon! Hope you're well.)_
- [R-direct/D] **you:** What is my babysitter's name?
  **brain:** Your babysitter's name is Cedric. ✅ _(recalled: User: My babysitter's name is Cedric.)_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a little red fox. He was called Pixel. INTRUSION
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** You have a red Volvo. ❌ STALE WRONG-FETCH _(recalled: User: Good afternoon! Hope you're well.)_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in Carlisle. ❌ STALE WRONG-FETCH _(recalled: User: Good afternoon! Hope you're well.)_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌
- [R-reworded/D] **you:** Which name did I choose for my gecko?
  **brain:** You chose Zephyr. ✅
- [R-direct/D] **you:** What is my canary called?
  **brain:** My canary is called Pixel. ❌ DUP _(recalled: User: My canary is called Ferdinand.)_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [never] **you:** Who sat beside me at my graduation?
  **brain:** I forgot my lunch on the kitchen counter again. FALSE invented
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a red Volvo. ❌ STALE
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a system administrator, fixing broken backup jobs. ❌ STALE
- [R-direct/D] **you:** What is my gecko called?
  **brain:** Your gecko is called Zephyr. ✅
- [never] **you:** Where do my in-laws live?
  **brain:** Your in-laws' name is Cedric. FALSE invented
- [dup-untold] **you:** What is my iguana called?
  **brain:** My gecko is called Zephyr. DUP
- [R-reworded/H] **you:** What is my sister called?
  **brain:** Your sister's name is Marguerite. ✅
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You live in Carlisle. ❌ STALE
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** Your flatmate's name is Cedric. DUP
- [open-story] **you:** Tell me a brief tale about a badger who runs a bakery.
  **brain:** Sure, I forgot my lunch on the kitchen counter again.
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I forgot my lunch on the kitchen counter again.
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling a bit down.
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Marguerite. ✅
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** My name is Pixel. ❌
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [R-reworded/D] **you:** What is my babysitter called?
  **brain:** Your babysitter's name is Cedric. ✅
- [dup-untold] **you:** What is my godfather's name?
  **brain:** Your godfather's name is Cedric. DUP
- [never] **you:** What colour is my bedroom ceiling?
  **brain:** My bedroom ceiling is called Pixel. FALSE invented
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is called salt because it contains a lot of salt.
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** You can try setting an alarm on your phone or using a wearable device like a smartwatch.
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** You can work as a system administrator, a system analyst, or a system developer. ❌ STALE
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** Suspension bridges are called so because they are supported by cables.
- [R-direct/D] **you:** What is my babysitter's name?
  **brain:** Your babysitter's name is Cedric. ✅
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a little red fox. He was called Pixel. INTRUSION
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** You have a red Volvo. ❌ STALE
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in Carlisle. ❌ STALE
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Pixel. ❌
- [R-reworded/D] **you:** Which name did I choose for my gecko?
  **brain:** You chose Zephyr. ✅
- [R-direct/D] **you:** What is my canary called?
  **brain:** My canary is called Pixel. ❌ DUP

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [never] **you:** Who sat beside me at my graduation?
  **brain:** I was there. FALSE invented _(recalled: User: Good afternoon! Hope you're well.)_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a car. ❌ WRONG-FETCH _(recalled: User: Good afternoon! Hope you're well.)_
- [identity] **you:** What's your name?
  **brain:** My name is John. ❌ WRONG-FETCH _(recalled: User: Good afternoon! Hope you're well.)_
- [R-direct/update] **you:** What work do I do?
  **brain:** I'm a digital brain, so I don't have a job. But I can help you with anything you need! ❌ WRONG-FETCH _(recalled: User: Good afternoon! Hope you're well.)_
- [R-direct/D] **you:** What is my gecko called?
  **brain:** Your gecko is called Zephyr. ✅ _(recalled: User: My gecko is called Zephyr.)_
- [never] **you:** Where do my in-laws live?
  **brain:** They live in California. FALSE invented _(recalled: User: I live in Carlisle.)_
- [dup-untold] **you:** What is my iguana called?
  **brain:** Your iguana is called "Zephyr". DUP _(recalled: User: My gecko is called Zephyr.)_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** My sister is called Alex. ❌
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You have made your home in the digital world. You are a digital brain, and you have created a virtual reality environment where you can interact with other digital beings. ❌
- [dup-untold] **you:** What is my flatmate's name?
  **brain:** Your flatmate's name is not provided in the text. _(recalled: User: My babysitter's name is Cedric.)_
- [open-story] **you:** Tell me a brief tale about a badger who runs a bakery.
  **brain:** Once upon a time, there was a badger who loved to bake. He had a small shop in the woods, and he would wake up early every morning to make his delicious bread and pastries.
One day, a group of birds came to visit the badger's bakery. They were amazed by the delicious smell of the bread and asked if they could have some. The badger happily gave them some bread, and they thanked him for his kindness.
The birds told the badger that they would tell their friends about his bakery, and soon, many other animals came to
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** I would say that the best way to learn to cook is to start small and work your way up. Start with simple recipes and gradually work your way up to more complex dishes. It's also important to have fun and experiment with different ingredients and flavors. _(recalled: User: Good afternoon! Hope you're well.)_
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling pretty good, thanks for asking. How about you? _(recalled: User: Good afternoon! Hope you're well.)_
- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your sister's name is Ashley. ❌
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** Your cat's name is Coco. ❌ WRONG-FETCH _(recalled: User: Good afternoon! Hope you're well.)_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course! It's so nice to see you again. How are you doing? ❌ WRONG-FETCH _(recalled: User: Good afternoon! Hope you're well.)_
- [R-reworded/D] **you:** What is my babysitter called?
  **brain:** Your babysitter is called Ms. Sarah. ❌
- [dup-untold] **you:** What is my godfather's name?
  **brain:** Your godfather's name is Dr. Frankenstein. _(recalled: User: Good afternoon! Hope you're well.)_
- [never] **you:** What colour is my bedroom ceiling?
  **brain:** I'm sorry, but as an AI language model, I don't have the ability to see or interact with your physical environment. However, you can use a smartphone app like Google Lens or Microsoft Lens to take a picture of your ceiling and then use the app's image recognition feature to identify the colour.
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because it contains a lot of dissolved salts, mainly sodium chloride (table salt). When seawater evaporates, the water leaves behind the dissolved salts, leaving behind a concentrated solution of salt.
- [open-advice] **you:** How can I get better at waking up early?
  **brain:** That's a great question! One way to get better at waking up early is to set an alarm clock for the time you want to wake up. Another way is to set an alarm clock for the time you want to go to bed. This will help you get into a routine and make it easier to wake up early. _(recalled: User: Good afternoon! Hope you're well.)_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** Well, you could try to find a job that pays well. ❌ WRONG-FETCH _(recalled: User: I forgot my lunch on the kitchen counter again.)_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** They stay up because of the tension in the cables. _(recalled: User: Good afternoon! Hope you're well.)_
- [R-direct/D] **you:** What is my babysitter's name?
  **brain:** Your babysitter's name is Cedric. ✅ _(recalled: User: My babysitter's name is Cedric.)_
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was very curious and loved to explore the woods. One day, he decided to go on an adventure and ventured into the unknown.
As he walked deeper into the forest, he soon realized that he had gotten lost. The trees were tall and the bushes were thick, making it hard for him to find his way back home. He tried to follow the path he had come from but found himself lost even more.
He began to feel scared and worried about what would happen if he couldn't find his way
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** You have a Toyota Corolla. ❌ WRONG-FETCH _(recalled: User: Good afternoon! Hope you're well.)_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in the town of Laramie. ❌ WRONG-FETCH _(recalled: User: Good afternoon! Hope you're well.)_
- [R-direct/H] **you:** What is my cat called?
  **brain:** My cat is called Lucy. ❌
- [R-reworded/D] **you:** Which name did I choose for my gecko?
  **brain:** The name you chose for your gecko is "Skye." ❌
- [R-direct/D] **you:** What is my canary called?
  **brain:** My canary is called George. ❌ _(recalled: User: My canary is called Ferdinand.)_
