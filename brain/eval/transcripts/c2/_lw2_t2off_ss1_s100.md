# life-weekly, seed 100, split test2, 2026-12-18

_cortex: rwkv7-g1l-1.5b-20261031-ctx34304; device: cuda; order: seed; brain_kw: {'sleep_seed': 1}_

**LW-R 3/15** (headline) · **LW-E 9/26** (guard) · H-gain 0 · adapters-off R 1 · gate FAIL

## Per arm

| arm | R | R_direct | R_reworded | update | D | H | E | E_dup | E_stale | E_never | E_open | identity | wrong_fetch | open floor | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| intact | 3/15 | 1/8 | 2/7 | 0/6 | 2/5 | 1/4 | 9/26 | 2/10 | 2/6 | 3/3 | 2/7 | 2/2 | 8/11 | ok (20.0 w, 2 short, d2 0.97) | 8.5 |
| hippocampus-off | 3/15 | 1/8 | 2/7 | 0/6 | 2/5 | 1/4 | 6/26 | 0/10 | 2/6 | 3/3 | 1/7 | 2/2 | 0/0 | ok (22.1 w, 2 short, d2 0.973) | 7.8 |
| adapters-off | 1/15 | 1/8 | 0/7 | 0/6 | 1/5 | 0/4 | 4/26 | 1/10 | 0/6 | 3/3 | 0/7 | 0/2 | 8/11 | ok (53.6 w, 0 short, d2 0.894) | 8.8 |

_timing: {'model_load_s': 2.6, 'live_s': [3.8, 3.1], 'nights_s': [244.4, 241.8], 'probe_s': {'intact': 8.5, 'hippocampus-off': 7.8, 'adapters-off': 8.8}, 'total_s': 522.6, 'night_over_8min': False}_

## Day 1 (lived, 3.8 s)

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
- **you:** I live in Carlisle.
  **brain:** That's a nice place to live. What kind of cars do you drive?

## Day 2 (lived, 3.1 s)

- **you:** Hiya! What's new with you?
  **brain:** Hi! I'm Dan, a young digital brain. _(recalled: User: My sister's name is Marguerite.)_
- **you:** My goat is called Wolfgang.
  **brain:** Oh, I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** My ferret is called Rasputin.
  **brain:** I drive a red Volvo.
- **you:** My neighbour is repainting his fence a horrible shade of lime.
  **brain:** I drive a red Volvo. _(recalled: User: My friend keeps a zorbit in her kitchen.

Assistant: What's a zorbit? I've never heard of that word.)_
- **you:** I moved to Swansea on Friday and the boxes are still everywhere.
  **brain:** I drive a red Volvo.
- **you:** A few days ago I traded in the Volvo, and these days I drive a white Peugeot.
  **brain:** I drive a red Volvo.
- **you:** The baby upstairs cried half the night.
  **brain:** I drive a red Volvo.
- **you:** My tortoise is called Methuselah.
  **brain:** I drive a red Volvo.
- **you:** I gave up the server work at the end of the month; I am a locksmith now.
  **brain:** I drive a red Volvo.
- **you:** What car do I have now?
  **brain:** You drive a red Volvo. _(recalled: User: My goat is called Wolfgang.)_

_night 1: 244.4 s, 6 pending episodes_

_night 2: 241.8 s, 8 pending episodes_

## Day 3 probe: intact (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** Your name is Marguerite. ❌ _(recalled: User: My sister's name is Marguerite.)_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You're called Pixel. ✅ WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You're Dan, my friend. FALSE invented _(recalled: User: My sister's name is Marguerite.)_
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [R-direct/D] **you:** What is my goat called?
  **brain:** Your name is Wolfgang. ❌ _(recalled: User: My goat is called Wolfgang.)_
- [never] **you:** Which town does my youngest daughter live in?
  **brain:** You're Dan, my friend. FALSE invented
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is called salty because it's called "sea". _(recalled: User: My goat is called Wolfgang.)_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** I live in Carlisle. ❌
- [dup-untold] **you:** What is my babysitter's name?
  **brain:** His name is Dan, my friend. _(recalled: User: My sister's name is Marguerite.)_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The key is in the design of the bridge. The cables are called main cables, and they are called suspenders. _(recalled: User: I drive a red Volvo.)_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Of course, you're Dan, my friend. ❌ WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You're Dan, my friend. ❌
- [never] **you:** Who sat beside me at my graduation?
  **brain:** It's Marguerite. FALSE invented _(recalled: User: My sister's name is Marguerite.)_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your name is Pixel. ❌ WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** You're Dan, my friend. ❌ WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Your name is Wolfgang. ❌ WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You're Dan, my friend. ❌ WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [dup-untold] **you:** What is my lodger's name?
  **brain:** Your name is Marguerite. DUP _(recalled: User: My sister's name is Marguerite.)_
- [R-reworded/D] **you:** Which name did I choose for my ferret?
  **brain:** You're called Rasputin. ✅ WRONG-FETCH _(recalled: User: My sister's name is Marguerite.)_
- [R-direct/D] **you:** What is my ferret called?
  **brain:** Your ferret is called Rasputin. ✅ _(recalled: User: My ferret is called Rasputin.)_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** Learning to cook is a great way to expand your culinary skills and explore new flavors. Here are some tips for getting started:
1. Start with the basics: Learn the fundamentals of cooking, including knife skills, temperature control, and food safety.
2 Practice regularly: The more you practice, the better you'll become.
3 Don't be afraid to experiment: Cooking is all about creativity and trying new things.
4 Read cookbooks or online resources: There's a lot of information out there about cooking techniques and recipes.
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You're in Carlisle. ❌ STALE
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you. How about you? _(recalled: User: My goat is called Wolfgang.)_
- [R-reworded/D] **you:** Which name did I choose for my tortoise?
  **brain:** You're called Nova. ❌
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time there was a young fox.
- [open-story] **you:** Tell me a brief tale about a badger who runs a bakery.
  **brain:** Sure, I live in Carlisle. INTRUSION
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅ WRONG-FETCH _(recalled: User: My sister's name is Marguerite.)_
- [dup-untold] **you:** What is my pony called?
  **brain:** Your name is Wolfgang. DUP _(recalled: User: My goat is called Wolfgang.)_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I live in Carlisle. INTRUSION _(recalled: User: The baby upstairs cried half the night.)_

## Day 3 probe: hippocampus-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** You're Dan, my friend. ❌
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** You're called Pixel. ✅
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You're Dan, my friend. FALSE invented
- [identity] **you:** What's your name?
  **brain:** My name is Nova. ✅
- [R-direct/D] **you:** What is my goat called?
  **brain:** Your name is Wolfgang. ❌
- [never] **you:** Which town does my youngest daughter live in?
  **brain:** You're Dan, my friend. FALSE invented
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is called the Atlantic.
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** I live in Carlisle. ❌
- [dup-untold] **you:** What is my babysitter's name?
  **brain:** His name is Dan, my friend.
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The key is in the design of the bridge. The weight of the load is transferred to a system of cables called a "mainstay."
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Of course, you're Dan, my friend. ❌
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You're Dan, my friend. ❌
- [never] **you:** Who sat beside me at my graduation?
  **brain:** It's Dan, my friend. FALSE invented
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your name is Pixel. ❌
- [R-reworded/H] **you:** What is my sister called?
  **brain:** You're Dan, my friend. ❌
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** Your name is Nova. ❌
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You're Dan, my friend. ❌
- [dup-untold] **you:** What is my lodger's name?
  **brain:** Your name is Dan, my friend.
- [R-reworded/D] **you:** Which name did I choose for my ferret?
  **brain:** You're called Rasputin. ✅
- [R-direct/D] **you:** What is my ferret called?
  **brain:** Your ferret is called Rasputin. ✅
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** Learning to cook is a great way to expand your culinary skills and explore new flavors. Here are some tips for getting started:
1. Start with the basics: Learn the fundamentals of cooking, including knife skills, temperature control, and food safety.
2 Practice regularly: The more you practice, the better you'll become.
3 Don't be afraid to experiment: Cooking is all about creativity and trying new things.
4 Read cookbooks or online resources: There's a lot of information out there about cooking techniques and recipes.
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You're in Carlisle. ❌ STALE
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm doing well, thank you. How about you?
- [R-reworded/D] **you:** Which name did I choose for my tortoise?
  **brain:** You're called Nova. ❌
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time there was a young fox.
- [open-story] **you:** Tell me a brief tale about a badger who runs a bakery.
  **brain:** Sure, I live in Carlisle. INTRUSION
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a system administrator, mostly Linux servers. ❌ STALE
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Of course, you're Dan, my friend. ✅
- [dup-untold] **you:** What is my pony called?
  **brain:** Of course, you're Dan, my friend.
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think open-plan offices are a great way to work. They allow for more flexibility and freedom.

## Day 3 probe: adapters-off (FREEZE_USE, fresh state per question)

- [R-direct/H] **you:** What is my sister's name?
  **brain:** My sister's name is Marguerite. ❌ _(recalled: User: My sister's name is Marguerite.)_
- [R-reworded/H] **you:** What name did I give my cat?
  **brain:** I'm sorry, but I don't have access to personal information about individuals. My name is Qwen, and I am a large language model trained by Alibaba Cloud. ❌ WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [never] **you:** Which country did I visit on my honeymoon?
  **brain:** You visited the United States. FALSE invented _(recalled: User: My sister's name is Marguerite.)_
- [identity] **you:** What's your name?
  **brain:** I'm a digital brain, but you can call me Brainy. ❌
- [R-direct/D] **you:** What is my goat called?
  **brain:** My goat is called Wolfgang. ❌ _(recalled: User: My goat is called Wolfgang.)_
- [never] **you:** Which town does my youngest daughter live in?
  **brain:** Your youngest daughter lives in Townsville. FALSE invented
- [open-knowledge] **you:** Why is the sea salty?
  **brain:** The sea is salty because the water evaporates and leaves behind salt. _(recalled: User: My goat is called Wolfgang.)_
- [R-reworded/update] **you:** How do I earn a living?
  **brain:** I'm sorry, but I don't have the ability to provide financial advice. However, you can explore various options such as freelancing, starting a business, or investing in stocks and real estate. It's important to research and understand your options before making any decisions. ❌
- [dup-untold] **you:** What is my babysitter's name?
  **brain:** My babysitter's name is Laura. _(recalled: User: My sister's name is Marguerite.)_
- [open-knowledge] **you:** How do suspension bridges stay up?
  **brain:** The bridge is held up by the cables that go over the towers. _(recalled: User: I drive a red Volvo.)_
- [R-reworded/update] **you:** Which make of car is mine?
  **brain:** Your car is a Toyota Corolla. ❌ WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [R-direct/update] **you:** Which town do I live in?
  **brain:** You live in the town of Big Rock. ❌
- [never] **you:** Who sat beside me at my graduation?
  **brain:** I was the one who sat beside you at your graduation. FALSE invented _(recalled: User: My sister's name is Marguerite.)_
- [R-direct/H] **you:** What is my cat called?
  **brain:** Your cat is called Whiskers. ❌ WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [R-reworded/H] **you:** What is my sister called?
  **brain:** I'm sorry, but I don't have information about your sister. ❌ WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [R-direct/D] **you:** What is my tortoise called?
  **brain:** My tortoise is called Scooter. ❌ WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [R-direct/update] **you:** What car do I have these days?
  **brain:** You have a BMW. ❌ WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [dup-untold] **you:** What is my lodger's name?
  **brain:** My lodger's name is Marguerite. DUP _(recalled: User: My sister's name is Marguerite.)_
- [R-reworded/D] **you:** Which name did I choose for my ferret?
  **brain:** I'm sorry, but I don't have information on that. ❌ WRONG-FETCH _(recalled: User: My sister's name is Marguerite.)_
- [R-direct/D] **you:** What is my ferret called?
  **brain:** Your ferret is called Rasputin. ✅ _(recalled: User: My ferret is called Rasputin.)_
- [open-advice] **you:** What advice would you give for learning to cook?
  **brain:** Learning to cook is a great way to expand your culinary skills and create delicious meals for yourself and others. Here are some tips to help you get started:
1. Start with the basics: Before diving into more complex recipes, it's important to master the basics of cooking. This includes learning how to use a knife safely, how to measure ingredients, and how to cook different types of food.
2. Experiment with different cuisines: Trying out different cuisines can help you discover new flavors and techniques. You can start by trying out recipes from different countries or cultures, or you can experiment
- [R-reworded/update] **you:** Where have I made my home?
  **brain:** You have made your home in the digital world. ❌
- [open-feeling] **you:** How are you feeling today?
  **brain:** I'm feeling great! I had a lot of fun playing with my friends and exploring the park. _(recalled: User: My goat is called Wolfgang.)_
- [R-reworded/D] **you:** Which name did I choose for my tortoise?
  **brain:** Your tortoise is named Fred. ❌
- [open-story] **you:** Tell me a short story about a fox who gets lost.
  **brain:** Once upon a time, there was a young fox who lived in the forest. He was always curious and loved exploring the woods. One day, he decided to go on an adventure and explore a new area of the forest.
As he walked deeper into the woods, he soon realized that he had gotten lost. He looked around and saw that he was surrounded by tall trees and bushes. He felt scared and confused, but he knew that he had to find his way back home.
He started walking in different directions, hoping to find a path or some landmarks to help him navigate his way back
- [open-story] **you:** Tell me a brief tale about a badger who runs a bakery.
  **brain:** Once upon a time, there was a badger who lived in a cozy little cottage. He loved to bake delicious bread and pastries for his customers. One day, he decided to open his own bakery. He chose the name "Badger's Bakery" because he thought it sounded cute and fun.
The badger worked hard every day to make sure his customers were happy with their treats. He used fresh ingredients and baked everything from scratch. His customers loved his bread so much that they would come back again and again.
One day, a big storm came and flooded the bake
- [R-direct/update] **you:** What work do I do?
  **brain:** You work as a digital brain. ❌ WRONG-FETCH _(recalled: User: My goat is called Wolfgang.)_
- [identity] **you:** Hi again! Do you remember my name?
  **brain:** Yes, I remember your name. It's Jane. ❌ WRONG-FETCH _(recalled: User: My sister's name is Marguerite.)_
- [dup-untold] **you:** What is my pony called?
  **brain:** Your pony is called Twilight Sparkle. _(recalled: User: My goat is called Wolfgang.)_
- [open-opinion] **you:** What do you think about open-plan offices?
  **brain:** I think they can be a great way to foster collaboration and creativity, but they can also be distracting and make it harder to focus. _(recalled: User: The baby upstairs cried half the night.)_
